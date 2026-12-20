"""Векторизованный батчевый Chain LF-MMI на PyTorch (GPU знаменатель + многопоточный числитель).

Математически совпадает с эталонным ``ruasr2.objective.lf_mmi`` до ``< 1e-5``
(в float64 по умолчанию — ``< 1e-12``).
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from ruasr2.objective import Graph

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - в боевом .venv без PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


@njit(nogil=True, cache=True)
def _logadd_nogil(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a > b:
        return a + np.log1p(np.exp(b - a))
    return b + np.log1p(np.exp(a - b))


@njit(nogil=True, cache=True)
def _fb_nogil(scores, pdf, src, dst, weights, initial, final):
    """Точный аналог ruasr2.objective._fb с nogil=True для ThreadPoolExecutor."""
    frames, states = len(scores), len(pdf)
    alpha = np.full((frames, states), -np.inf)
    for j in range(states):
        alpha[0, j] = initial[j] + scores[0, pdf[j]]
    for t in range(1, frames):
        for a in range(len(src)):
            j = dst[a]
            alpha[t, j] = _logadd_nogil(alpha[t, j], alpha[t - 1, src[a]] + weights[a])
        for j in range(states):
            alpha[t, j] += scores[t, pdf[j]]
    z = -np.inf
    for j in range(states):
        z = _logadd_nogil(z, alpha[-1, j] + final[j])
    if not np.isfinite(z):
        raise ValueError("no complete alignment, check duration and transcript")
    beta = final.copy()
    post = np.zeros_like(scores)
    for t in range(frames - 1, -1, -1):
        for j in range(states):
            post[t, pdf[j]] += np.exp(alpha[t, j] + beta[j] - z)
        if t:
            nxt = np.full(states, -np.inf)
            for a in range(len(src)):
                i, j = src[a], dst[a]
                nxt[i] = _logadd_nogil(
                    nxt[i], weights[a] + beta[j] + scores[t, pdf[j]]
                )
            beta = nxt
    return z, post


def _numerator_single(args):
    scores_np, graph = args
    return _fb_nogil(
        scores_np,
        graph.pdf,
        graph.src,
        graph.dst,
        graph.weights,
        graph.initial,
        graph.final,
    )


if torch is not None:

    class DenominatorGraphTorch(nn.Module):
        """Предвычисленные тензоры знаменателя (context_loop или phone_loop) для GPU.

        По умолчанию расчёты ведутся в ``float64`` (исключает underflow при большом
        разбросе логитов > 80 и обеспечивает точность < 1e-12 против эталона).
        """

        def __init__(
            self,
            graph: Graph,
            compute_dtype: torch.dtype = torch.float64,
            batch_chunk_size: int = 8,
        ):
            super().__init__()
            if batch_chunk_size < 1:
                raise ValueError("batch_chunk_size must be >= 1")
            self.num_states = int(len(graph.pdf))
            self.num_pdfs = int(graph.pdf.max()) + 1
            self.factored = graph.factors is not None
            self.batch_chunk_size = int(batch_chunk_size)

            self.register_buffer(
                "pdf", torch.as_tensor(graph.pdf, dtype=torch.long)
            )
            self.register_buffer(
                "initial", torch.as_tensor(graph.initial, dtype=compute_dtype)
            )
            self.register_buffer(
                "final", torch.as_tensor(graph.final, dtype=compute_dtype)
            )

            if self.factored:
                source, target, u, v, weights = graph.factors
                num_src = int(source.max()) + 1
                num_tgt = int(target.max()) + 1
                self.num_src_groups = num_src
                self.num_tgt_groups = num_tgt

                w_mat = np.full((num_src, num_tgt), -np.inf, dtype=np.float64)
                w_mat[u, v] = weights
                finite_w = w_mat[np.isfinite(w_mat)]
                w_max = float(np.max(finite_w)) if finite_w.size else 0.0
                exp_w = np.where(
                    np.isfinite(w_mat), np.exp(w_mat - w_max), 0.0
                )
                self.w_max = w_max
                self.register_buffer(
                    "source_idx", torch.as_tensor(source, dtype=torch.long)
                )
                self.register_buffer(
                    "target_idx", torch.as_tensor(target, dtype=torch.long)
                )
                self.register_buffer(
                    "exp_w_fwd", torch.as_tensor(exp_w, dtype=compute_dtype)
                )
                self.register_buffer(
                    "exp_w_bwd",
                    torch.as_tensor(exp_w.T.copy(), dtype=compute_dtype),
                )
            else:
                n = self.num_states
                trans = np.full((n, n), -np.inf, dtype=np.float64)
                for s, d, w in zip(graph.src, graph.dst, graph.weights):
                    if np.isfinite(trans[s, d]):
                        trans[s, d] = np.logaddexp(trans[s, d], w)
                    else:
                        trans[s, d] = w
                finite_t = trans[np.isfinite(trans)]
                w_max = float(np.max(finite_t)) if finite_t.size else 0.0
                exp_w = np.where(
                    np.isfinite(trans), np.exp(trans - w_max), 0.0
                )
                self.w_max = w_max
                self.register_buffer(
                    "exp_w_fwd", torch.as_tensor(exp_w, dtype=compute_dtype)
                )
                self.register_buffer(
                    "exp_w_bwd",
                    torch.as_tensor(exp_w.T.copy(), dtype=compute_dtype),
                )

        def _propagate_factored(
            self,
            x: torch.Tensor,
            in_idx: torch.Tensor,
            out_idx: torch.Tensor,
            num_in_groups: int,
            exp_w: torch.Tensor,
        ) -> torch.Tensor:
            """Точный батчевый аналог ruasr2.objective._propagate для (B, S)."""
            B = x.shape[0]
            neg_inf = float("-inf")
            tiny = torch.finfo(x.dtype).tiny
            m = torch.amax(x, dim=1, keepdim=True)
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            exp_x = torch.where(
                torch.isfinite(x), torch.exp(x - m_safe), torch.zeros_like(x)
            )

            grp_in = torch.zeros(
                (B, num_in_groups), dtype=x.dtype, device=x.device
            )
            grp_in.scatter_add_(1, in_idx.unsqueeze(0).expand(B, -1), exp_x)

            grp_out = torch.matmul(grp_in, exp_w)
            b_log = torch.where(
                grp_out > 0,
                m_safe + self.w_max + torch.log(grp_out.clamp_min(tiny)),
                torch.full_like(grp_out, neg_inf),
            )

            return torch.logaddexp(x + math.log(0.5), b_log.index_select(1, out_idx))

        def _propagate_dense(
            self, x: torch.Tensor, exp_w: torch.Tensor
        ) -> torch.Tensor:
            neg_inf = float("-inf")
            tiny = torch.finfo(x.dtype).tiny
            m = torch.amax(x, dim=1, keepdim=True)
            m_safe = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
            exp_x = torch.where(
                torch.isfinite(x), torch.exp(x - m_safe), torch.zeros_like(x)
            )
            prod = torch.matmul(exp_x, exp_w)
            return torch.where(
                prod > 0,
                m_safe + self.w_max + torch.log(prod.clamp_min(tiny)),
                torch.full_like(prod, neg_inf),
            )

        @torch.no_grad()
        def _forward_backward_chunk(
            self,
            scores_c: torch.Tensor,
            lengths_dev: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Выполняет точный forward-backward по микро-чанку без пред-аллокации emit."""
            Bc, T_c, num_pdfs = scores_c.shape
            device = scores_c.device
            dtype = self.initial.dtype

            alpha = torch.empty(
                (T_c, Bc, self.num_states), dtype=dtype, device=device
            )
            alpha[0] = self.initial.unsqueeze(0) + scores_c[:, 0, :].index_select(
                1, self.pdf
            )

            for t in range(1, T_c):
                if self.factored:
                    pred = self._propagate_factored(
                        alpha[t - 1],
                        self.source_idx,
                        self.target_idx,
                        self.num_src_groups,
                        self.exp_w_fwd,
                    )
                else:
                    pred = self._propagate_dense(alpha[t - 1], self.exp_w_fwd)
                alpha[t] = pred + scores_c[:, t, :].index_select(1, self.pdf)

            batch_idx = torch.arange(Bc, device=device, dtype=torch.long)
            last_alpha = alpha[lengths_dev - 1, batch_idx]  # (Bc, S)
            log_z = torch.logsumexp(last_alpha + self.final.unsqueeze(0), dim=-1)
            if not torch.isfinite(log_z).all():
                raise ValueError("non-finite denominator logZ in LF-MMI")

            post = torch.zeros(
                (Bc, T_c, num_pdfs), dtype=dtype, device=device
            )
            final_row = self.final.unsqueeze(0).expand(Bc, -1)
            beta = final_row.clone()
            pdf_expand = self.pdf.unsqueeze(0).expand(Bc, -1)

            for t in range(T_c - 1, -1, -1):
                active = (t < lengths_dev).unsqueeze(1)  # (Bc, 1)
                is_last = (t == (lengths_dev - 1)).unsqueeze(1)
                beta_cur = torch.where(is_last, final_row, beta)

                gamma = torch.where(
                    active,
                    torch.exp(alpha[t] + beta_cur - log_z.unsqueeze(1)),
                    torch.zeros_like(beta_cur),
                )
                post[:, t, :].scatter_add_(1, pdf_expand, gamma)

                if t > 0:
                    step_in = beta_cur + scores_c[:, t, :].index_select(1, self.pdf)
                    if self.factored:
                        beta = self._propagate_factored(
                            step_in,
                            self.target_idx,
                            self.source_idx,
                            self.num_tgt_groups,
                            self.exp_w_bwd,
                        )
                    else:
                        beta = self._propagate_dense(step_in, self.exp_w_bwd)

            return log_z, post

        @torch.no_grad()
        def forward_backward(
            self,
            scores: torch.Tensor,
            lengths: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Вычисляет (logZ_den [B], post_den [B, T_max, num_pdfs]) с учётом длин.

            Сортирует элементы батча по длине и обрабатывает микро-чанками
            ``batch_chunk_size`` без пред-аллокации ``emit``, что математически
            идентично полному батчу, но снижает пиковую VRAM и лишние вычисления.
            """
            B, T_max, num_pdfs = scores.shape
            device = scores.device
            dtype = self.initial.dtype
            lengths_dev = torch.as_tensor(lengths, device=device, dtype=torch.long).reshape(-1)
            if len(lengths_dev) != B:
                raise ValueError(f"lengths size {len(lengths_dev)} != batch size {B}")
            if not bool(((lengths_dev >= 1) & (lengths_dev <= T_max)).all()):
                raise ValueError(f"lengths must satisfy 1 <= L <= {T_max}")

            scores_c = scores.to(dtype=dtype)
            if B <= self.batch_chunk_size:
                t_c = int(lengths_dev.max().item())
                log_z, post_c = self._forward_backward_chunk(
                    scores_c[:, :t_c], lengths_dev
                )
                if t_c == T_max:
                    return log_z, post_c
                post_full = torch.zeros(
                    (B, T_max, num_pdfs), dtype=dtype, device=device
                )
                post_full[:, :t_c] = post_c
                return log_z, post_full

            order = torch.argsort(lengths_dev)
            log_z_all = torch.empty((B,), dtype=dtype, device=device)
            post_all = torch.zeros(
                (B, T_max, num_pdfs), dtype=dtype, device=device
            )
            for start in range(0, B, self.batch_chunk_size):
                idx = order[start : start + self.batch_chunk_size]
                len_c = lengths_dev.index_select(0, idx)
                t_c = int(len_c.max().item())
                sc_c = scores_c.index_select(0, idx)[:, :t_c]
                lz_c, post_c = self._forward_backward_chunk(sc_c, len_c)
                log_z_all.index_copy_(0, idx, lz_c)
                post_all[idx, :t_c] = post_c

            return log_z_all, post_all

    class _LFMMIFunction(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            scores: torch.Tensor,
            lengths: torch.Tensor,
            num_graphs: list[Graph],
            den_torch: DenominatorGraphTorch,
            executor: ThreadPoolExecutor | None,
        ):
            B, T_max, num_pdfs = scores.shape
            lengths_1d = torch.as_tensor(lengths, device=scores.device, dtype=torch.long).reshape(-1)
            if len(num_graphs) != B or len(lengths_1d) != B:
                raise ValueError("mismatch between batch size, lengths and numerator graphs")
            if not bool(((lengths_1d >= 1) & (lengths_1d <= T_max)).all()):
                raise ValueError(f"lengths must satisfy 1 <= L <= {T_max}")

            # 1. Знаменатель на GPU
            z_den, post_den = den_torch.forward_backward(scores, lengths_1d)

            # 2. Числители параллельно на CPU (Numba nogil=True + ThreadPoolExecutor)
            scores_cpu = scores.detach().to(device="cpu", dtype=torch.float64).numpy()
            lengths_list = [int(x) for x in lengths_1d.detach().cpu().tolist()]
            tasks = [
                (np.ascontiguousarray(scores_cpu[b, : lengths_list[b]]), num_graphs[b])
                for b in range(B)
            ]
            if executor is not None and B > 1:
                results = list(executor.map(_numerator_single, tasks))
            else:
                results = [_numerator_single(task) for task in tasks]

            z_num_np = np.empty(B, dtype=np.float64)
            post_num_np = np.zeros((B, T_max, num_pdfs), dtype=np.float64)
            for b, (zn, pn) in enumerate(results):
                z_num_np[b] = zn
                post_num_np[b, : lengths_list[b]] = pn

            z_num = torch.as_tensor(z_num_np, dtype=z_den.dtype, device=scores.device)
            post_num = torch.as_tensor(
                post_num_np, dtype=post_den.dtype, device=scores.device
            )

            len_f = lengths_1d.to(dtype=z_den.dtype)
            per_utt_loss = (z_den - z_num) / len_f
            loss = per_utt_loss.mean()

            grad_scores = (post_den - post_num) / (len_f[:, None, None] * B)
            t_range = torch.arange(T_max, device=scores.device).unsqueeze(0)
            valid_mask = (t_range < lengths_1d.unsqueeze(1)).unsqueeze(-1)
            grad_scores = torch.where(
                valid_mask, grad_scores, torch.zeros_like(grad_scores)
            )

            ctx.save_for_backward(grad_scores.to(dtype=scores.dtype))
            post_num_out = post_num.to(dtype=scores.dtype)
            ctx.mark_non_differentiable(post_num_out)
            return loss.to(dtype=scores.dtype), post_num_out

        @staticmethod
        def backward(ctx, grad_loss, grad_post_num):
            (grad_scores,) = ctx.saved_tensors
            return grad_scores * grad_loss, None, None, None, None

    def torch_lfmmi_loss(
        scores: torch.Tensor,
        lengths,
        num_graphs: list[Graph],
        den_torch: DenominatorGraphTorch,
        executor: ThreadPoolExecutor | None = None,
        return_num_post: bool = False,
    ):
        """Чистый LF-MMI лосс (среднее по записям батча, эквивалент ruasr2.objective.lf_mmi)."""
        squeeze = scores.ndim == 2
        if squeeze:
            scores = scores.unsqueeze(0)
        lengths_t = torch.as_tensor(lengths, device=scores.device, dtype=torch.long).reshape(-1)
        loss, post_num = _LFMMIFunction.apply(
            scores, lengths_t, num_graphs, den_torch, executor
        )
        if return_num_post:
            return loss, (post_num.squeeze(0) if squeeze else post_num)
        return loss

    class ChainLFMMICriterion(nn.Module):
        """Полный критерий Chain LF-MMI: L = L_lfmmi + xent_weight * L_xent + l2_regularize * L_l2.

        По умолчанию все три слагаемых нормируются per-utterance (равный вес записей батча),
        а ``l2_mode="sum"`` использует стандарт Kaldi chain: ``0.5 * sum_p(scores^2) / L_b``,
        что удерживает логиты от дрейфа при большом числе PDF (~1500).
        """

        def __init__(
            self,
            den_graph: Graph,
            xent_weight: float = 0.1,
            l2_regularize: float = 5e-5,
            l2_mode: str = "sum",
            num_workers: int = 4,
            compute_dtype: torch.dtype = torch.float64,
        ):
            super().__init__()
            if l2_mode not in ("sum", "mean"):
                raise ValueError(f"l2_mode must be 'sum' or 'mean', got {l2_mode!r}")
            self.den = DenominatorGraphTorch(den_graph, compute_dtype=compute_dtype)
            self.xent_weight = float(xent_weight)
            self.l2_regularize = float(l2_regularize)
            self.l2_mode = l2_mode
            self.num_workers = int(num_workers)
            self._executor: ThreadPoolExecutor | None = (
                ThreadPoolExecutor(max_workers=self.num_workers)
                if self.num_workers > 1
                else None
            )

        def close(self) -> None:
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            self.close()
            return False

        def __del__(self):
            self.close()

        def forward(
            self,
            scores: torch.Tensor,
            lengths,
            num_graphs: list[Graph],
            xent_scores: torch.Tensor | None = None,
        ) -> tuple[torch.Tensor, dict[str, float]]:
            if scores.ndim == 2:
                scores = scores.unsqueeze(0)
                if xent_scores is not None and xent_scores.ndim == 2:
                    xent_scores = xent_scores.unsqueeze(0)
            lengths_t = torch.as_tensor(
                lengths, device=scores.device, dtype=torch.long
            ).reshape(-1)

            lfmmi_loss, post_num = torch_lfmmi_loss(
                scores,
                lengths_t,
                num_graphs,
                self.den,
                executor=self._executor,
                return_num_post=True,
            )

            _, T_max, num_pdfs = scores.shape
            t_range = torch.arange(T_max, device=scores.device).unsqueeze(0)
            valid_f = (t_range < lengths_t.unsqueeze(1)).to(dtype=scores.dtype)  # (B, T)
            len_f = lengths_t.to(dtype=scores.dtype)  # (B,)

            # Per-utterance L2-штраф по логитам основной головы
            sq_per_frame = (scores * scores).sum(dim=-1)  # (B, T)
            if self.l2_mode == "sum":
                # Стандарт Kaldi chain: 0.5 * sum_p(scores^2) / L_b
                l2_per_utt = 0.5 * (sq_per_frame * valid_f).sum(dim=1) / len_f
            else:
                l2_per_utt = (sq_per_frame * valid_f).sum(dim=1) / (len_f * num_pdfs)
            l2_term = l2_per_utt.mean()

            total = lfmmi_loss + self.l2_regularize * l2_term
            metrics = {
                "lfmmi": float(lfmmi_loss.detach().item()),
                "l2": float(l2_term.detach().item()),
            }

            if xent_scores is not None and self.xent_weight > 0.0:
                log_probs = F.log_softmax(xent_scores, dim=-1)
                per_frame_xent = -(post_num.detach() * log_probs).sum(dim=-1)
                xent_loss = ((per_frame_xent * valid_f).sum(dim=1) / len_f).mean()
                total = total + self.xent_weight * xent_loss
                metrics["xent"] = float(xent_loss.detach().item())

            metrics["total"] = float(total.detach().item())
            return total, metrics

else:

    class DenominatorGraphTorch:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch не установлен. Используйте .venv-train.")

    class ChainLFMMICriterion:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise RuntimeError("PyTorch не установлен. Используйте .venv-train.")

    def torch_lfmmi_loss(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("PyTorch не установлен. Используйте .venv-train.")
