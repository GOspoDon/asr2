"""Единый оркестратор GPU-обучения TDNN-F + Chain LF-MMI (Этапы 3, 4, 5а, 5б, 5в).

Поддерживает выбор стадий ``--stage mono | align_clean | tree | context_ce | calib_bn | context_lfmmi | all``
(включая списки через запятую, например ``--stage mono,align_clean``) и атомарное
возобновление ``--resume`` с сохранением весов, AdamW, номера шага и состояния RNG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ruasr2.context import Stats, accumulate_alignment, fit_tree
from ruasr2.evaluate import audio, corpus
from ruasr2.g2p import SIL, g2p_variants, normalize_text
from ruasr2.objective import (
    anchored_labels,
    bootstrap,
    context_loop,
    estimate_phone_bigram,
    transcript,
    viterbi,
)
from training.torch_lfmmi import ChainLFMMICriterion
from training.torch_tdnnf import (
    AudioAugmenter,
    ChainTdnnfNet,
    TorchPoveyMFCC,
)

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - в боевом .venv без PyTorch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


VALID_STAGES = (
    "mono",
    "align_clean",
    "tree",
    "context_ce",
    "calib_bn",
    "context_lfmmi",
)

# Расширенные фонетические вопросы русского языка (строго в рамках 43 фонем ruasr2).
RUSSIAN_PHONE_GROUPS: dict[str, list[str]] = {
    "vowels": ["a", "e", "i", "o", "u", "y"],
    "soft": [
        "bj", "dj", "fj", "gj", "hj", "kj", "lj", "mj", "nj", "pj",
        "rj", "sj", "tj", "vj", "zj", "ch", "sch", "j",
    ],
    "hard": [
        "b", "d", "f", "g", "h", "k", "l", "m", "n", "p",
        "r", "s", "t", "v", "z", "zh", "sh", "ts",
    ],
    "voiced": ["b", "d", "g", "z", "zh", "v", "bj", "dj", "gj", "zj", "vj"],
    "voiceless": [
        "p", "t", "k", "f", "s", "sh", "ts", "ch", "sch", "h",
        "pj", "tj", "kj", "fj", "sj", "hj",
    ],
    "sonorants": ["m", "n", "l", "r", "j", "mj", "nj", "lj", "rj"],
    "hushing": ["sh", "zh", "ch", "sch"],
    "sibilants": ["s", "z", "ts", "sj", "zj"],
    "stops": ["p", "b", "t", "d", "k", "g", "pj", "bj", "tj", "dj", "kj", "gj"],
    "fricatives": [
        "f", "v", "s", "z", "sh", "zh", "sch", "h",
        "fj", "vj", "sj", "zj", "hj",
    ],
    "labials": ["p", "b", "f", "v", "m", "pj", "bj", "fj", "vj", "mj"],
    "velars": ["k", "g", "h", "kj", "gj", "hj"],
    "coronals": [
        "t", "d", "s", "z", "n", "l", "r", "ts", "sh", "zh", "ch", "sch",
        "tj", "dj", "sj", "zj", "nj", "lj", "rj",
    ],
}


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch не установлен. Запускайте train_pipeline из окружения .venv-train."
        )


def parse_stages(stage_arg: str) -> list[str]:
    raw = [s.strip().lower() for s in stage_arg.split(",") if s.strip()]
    if not raw:
        raise ValueError("empty --stage argument")
    if "all" in raw:
        return list(VALID_STAGES)
    for s in raw:
        if s not in VALID_STAGES:
            raise ValueError(
                f"unknown stage {s!r}; valid stages: {', '.join(VALID_STAGES)}, all"
            )
    return raw


def build_training_lexicon(
    sentences: list[list[str]],
    lexicon_path: Path | None = None,
    max_variants: int = 2,
) -> tuple[list[str], dict[str, list[list[int]]]]:
    """Строит список фонем и словарь произношений (с вариантами g2p_variants)."""
    custom: dict[str, list[list[str]]] = {}
    if lexicon_path is not None and lexicon_path.is_file():
        for line in lexicon_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            word, *ph = line.lower().split()
            if not ph or SIL in ph:
                continue
            custom.setdefault(word, [])
            if ph not in custom[word]:
                custom[word].append(ph)

    entries: dict[str, list[list[str]]] = {}
    for w in sorted({w for s in sentences for w in s}):
        prons = custom.get(w) or g2p_variants(w, max_variants=max_variants)
        if not prons:
            raise ValueError(f"missing pronunciation for word: {w}")
        entries[w] = prons

    phones = [SIL] + sorted(
        {p for variants in entries.values() for seq in variants for p in seq}
    )
    ids = {p: i for i, p in enumerate(phones)}
    lex_ids = {
        w: [[ids[p] for p in seq] for seq in variants]
        for w, variants in entries.items()
    }
    return phones, lex_ids


def remap_lexicon_to_phones(
    sentences: list[list[str]],
    phones: list[str],
    lexicon_path: Path | None = None,
    max_variants: int = 2,
) -> dict[str, list[list[int]]]:
    """Привязывает словарь слов к уже зафиксированному списку фонем ``phones``."""
    ids = {p: i for i, p in enumerate(phones)}
    custom: dict[str, list[list[str]]] = {}
    if lexicon_path is not None and lexicon_path.is_file():
        for line in lexicon_path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            word, *ph = line.lower().split()
            if not ph or SIL in ph or not all(p in ids for p in ph):
                continue
            custom.setdefault(word, [])
            if ph not in custom[word]:
                custom[word].append(ph)

    lex_ids: dict[str, list[list[int]]] = {}
    for w in sorted({w for s in sentences for w in s}):
        prons = custom.get(w) or [
            seq
            for seq in g2p_variants(w, max_variants=max_variants)
            if seq and all(p in ids for p in seq)
        ]
        if not prons:
            raise ValueError(f"cannot map word {w!r} to fixed phone table")
        lex_ids[w] = [[ids[p] for p in seq] for seq in prons]
    return lex_ids


def save_triphone_stats(path: Path, stats: dict[tuple[int, int, int], Stats]) -> None:
    """Атомарно сохраняет трифонные достаточные статистики в NPZ."""
    if not stats:
        raise ValueError("empty triphone stats")
    keys = np.array(sorted(stats.keys()), dtype=np.int32)
    counts = np.array([stats[tuple(k)].count for k in keys], dtype=np.int64)
    totals = np.stack([stats[tuple(k)].total for k in keys], axis=0).astype(np.float64)
    squares = np.stack([stats[tuple(k)].square for k in keys], axis=0).astype(np.float64)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, keys=keys, counts=counts, totals=totals, squares=squares)
    os.replace(tmp, path)


def load_triphone_stats(path: Path) -> dict[tuple[int, int, int], Stats]:
    with np.load(path) as data:
        keys = data["keys"]
        counts = data["counts"]
        totals = data["totals"]
        squares = data["squares"]
    out: dict[tuple[int, int, int], Stats] = {}
    for k, c, t, sq in zip(keys, counts, totals, squares):
        out[(int(k[0]), int(k[1]), int(k[2]))] = Stats(int(c), t.copy(), sq.copy())
    return out


def _subtract_alignment_stats(
    stats: dict[tuple[int, int, int], Stats],
    graph,
    state_path: np.ndarray,
    frames: np.ndarray,
) -> None:
    """Вычитает вклад отбракованной записи из трифонных статистик (O(1) RAM)."""
    local: dict[tuple[int, int, int], Stats] = {}
    accumulate_alignment(local, graph, state_path, frames)
    for key, sub in local.items():
        cur = stats.get(key)
        if cur is None:
            continue
        new_count = cur.count - sub.count
        if new_count <= 0:
            del stats[key]
            continue
        new_total = cur.total - sub.total
        min_sq = (new_total * new_total) / float(new_count)
        new_square = np.maximum(cur.square - sub.square, min_sq)
        stats[key] = Stats(new_count, new_total, new_square)


def _atomic_write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(tmp, path)


def _capture_rng_state() -> dict:
    state: dict = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    if torch is not None:
        state["torch_cpu"] = torch.get_rng_state().detach().to(device="cpu", dtype=torch.uint8)
        if torch.cuda.is_available():
            state["torch_cuda"] = [
                s.detach().to(device="cpu", dtype=torch.uint8)
                for s in torch.cuda.get_rng_state_all()
            ]
    return state


def _restore_rng_state(state: dict | None) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if torch is not None:
        if "torch_cpu" in state:
            cpu_rng = state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8)
            torch.set_rng_state(cpu_rng)
        if "torch_cuda" in state and torch.cuda.is_available():
            try:
                cuda_states = [
                    s.detach().to(device="cpu", dtype=torch.uint8)
                    for s in state["torch_cuda"]
                ]
                torch.cuda.set_rng_state_all(cuda_states)
            except Exception:
                pass


def save_checkpoint_atomic(path: Path, payload: dict) -> None:
    _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: Path, map_location="cpu") -> dict:
    _require_torch()
    # weights_only=False необходим для восстановления rng_state (numpy/python) и метаданных.
    return torch.load(path, map_location=map_location, weights_only=False)


def _select_device(cfg: dict) -> "torch.device":
    _require_torch()
    req = str(cfg.get("device", "auto")).lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _select_subset_by_hours(
    items: list[tuple[str, str, Path]],
    max_hours: float | None,
    seed: int,
) -> list[int]:
    """Детерминированно отбирает подмножество записей до ``max_hours`` часов."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(items))
    if max_hours is None or max_hours <= 0:
        return [int(i) for i in order]
    target_sec = float(max_hours) * 3600.0
    chosen: list[int] = []
    acc = 0.0
    for idx in order:
        i = int(idx)
        try:
            info = sf.info(items[i][2])
            dur = float(info.duration)
        except Exception:
            dur = 4.0
        chosen.append(i)
        acc += dur
        if acc >= target_sec:
            break
    return chosen


def _load_kaldi_items(data_dir: Path) -> tuple[list[tuple[str, str, Path]], list[list[str]]]:
    raw_items = corpus(data_dir)
    items: list[tuple[str, str, Path]] = []
    sentences: list[list[str]] = []
    skipped = 0
    for entry in raw_items:
        words = normalize_text(entry[1])
        if not words or not all(g2p_variants(w, max_variants=1) for w in words):
            skipped += 1
            continue
        items.append(entry)
        sentences.append(words)
    if skipped:
        print(
            f"[data] Пропущено {skipped} записей с пустыми/непроизносимыми токенами в {data_dir}",
            flush=True,
        )
    if not items:
        raise ValueError(f"no valid pronounceable transcripts in {data_dir}")
    return items, sentences


def _resolve_path(base: Path, raw: str | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else (base / p)


def _make_augmenter(cfg: dict, base: Path, seed: int) -> AudioAugmenter | None:
    aug_cfg = cfg.get("augment", {})
    if not aug_cfg or not aug_cfg.get("enabled", True):
        return None
    rir_dir = _resolve_path(base, aug_cfg.get("rirs_noises_dir"))
    return AudioAugmenter(
        rirs_noises_dir=rir_dir if (rir_dir and rir_dir.exists()) else None,
        speed_factors=tuple(aug_cfg.get("speed_factors", (0.9, 1.0, 1.1))),
        rir_prob=float(aug_cfg.get("rir_prob", 0.35)),
        noise_prob=float(aug_cfg.get("noise_prob", 0.5)),
        snr_db_range=tuple(aug_cfg.get("snr_db_range", (10.0, 25.0))),
        gain_db_range=tuple(aug_cfg.get("gain_db_range", (-12.0, 6.0))),
        spec_augment=bool(aug_cfg.get("spec_augment", True)),
        seed=seed,
    )


def _frontend_from_cfg(cfg: dict) -> tuple[int, int]:
    fe = cfg.get("frontend") or {}
    model = cfg.get("model") if isinstance(cfg.get("model"), dict) else {}
    num_ceps = int(fe.get("num_ceps", model.get("num_ceps", 40)))
    delta_order = int(fe.get("delta_order", model.get("delta_order", 2)))
    return num_ceps, delta_order


def _profile_with_frontend(spec, cfg: dict, default_name: str):
    num_ceps, delta_order = _frontend_from_cfg(cfg)
    if spec is None:
        spec = default_name
    if isinstance(spec, str):
        payload = {"profile": spec}
    elif isinstance(spec, dict):
        payload = dict(spec)
    else:
        payload = spec
    if isinstance(payload, dict):
        payload.setdefault("num_ceps", num_ceps)
        payload.setdefault("delta_order", delta_order)
    return payload


def _make_mfcc(cfg: dict) -> TorchPoveyMFCC:
    num_ceps, _ = _frontend_from_cfg(cfg)
    return TorchPoveyMFCC(num_ceps=num_ceps)


def _collate_waveforms_to_mfcc(
    mfcc_layer: TorchPoveyMFCC,
    waveforms: list[np.ndarray],
    device: "torch.device",
    augmenter: AudioAugmenter | None = None,
    rng: np.random.Generator | None = None,
) -> tuple["torch.Tensor", "torch.Tensor", list[np.ndarray]]:
    """Извлекает MFCC для батча записей и упаковывает в (B, T_max, C) + lengths."""
    feats_list: list["torch.Tensor"] = []
    used_waves: list[np.ndarray] = []
    for pcm in waveforms:
        w = (
            augmenter.augment_waveform(pcm, rng=rng)
            if augmenter is not None
            else pcm.astype(np.float32)
        )
        if len(w) < 400:
            w = np.pad(w, (0, 400 - len(w)), mode="edge")
        used_waves.append(w)
        t_w = torch.from_numpy(w).to(device=device, dtype=torch.float32)
        feats_list.append(mfcc_layer(t_w))

    lengths = torch.tensor(
        [int(f.shape[0]) for f in feats_list], dtype=torch.long, device=device
    )
    max_t = int(lengths.max().item())
    feat_dim = int(getattr(mfcc_layer, "num_ceps", feats_list[0].shape[-1]))
    batch = torch.zeros((len(feats_list), max_t, feat_dim), dtype=torch.float32, device=device)
    for i, f in enumerate(feats_list):
        batch[i, : f.shape[0]] = f

    if augmenter is not None and augmenter.spec_augment:
        batch = augmenter.augment_features(batch, lengths=lengths, rng=rng)
    return batch, lengths, used_waves


def _stage_signature(stage_name: str, cfg: dict, extra: dict) -> str:
    payload = {"stage": stage_name, "cfg": cfg, "extra": extra}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf8")
    ).hexdigest()


def _lr_for_step(
    base_lr: float,
    min_lr: float,
    step: int,
    total_steps: int,
    warmup_steps: int = 0,
) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _run_ce_stage(
    stage_name: str,
    model: ChainTdnnfNet,
    items: list[tuple[str, str, Path]],
    sentences: list[list[str]],
    indices: list[int],
    phones: list[str],
    lex: dict[str, list[list[int]]],
    stage_cfg: dict,
    run_dir: Path,
    device: "torch.device",
    augmenter: AudioAugmenter | None,
    seed: int,
    resume: bool,
    tree: dict | None = None,
    phone_lm=None,
) -> Path:
    """Универсальный цикл обучения CE для стадий ``mono`` и ``context_ce`` с --resume."""
    _require_torch()
    if not indices:
        raise ValueError(f"{stage_name}: empty utterance list")

    stage_dir = run_dir / stage_name
    stage_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = stage_dir / "checkpoint.pt"
    final_path = stage_dir / f"{stage_name}_final.pt"
    log_path = stage_dir / "metrics.jsonl"

    if resume and final_path.is_file() and not ckpt_path.is_file():
        print(f"[{stage_name}] Финальный чекпоинт уже существует: {final_path}")
        return final_path

    if not resume:
        ckpt_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)

    epochs = int(stage_cfg.get("epochs", 2))
    batch_size = int(stage_cfg.get("batch_size", 16))
    base_lr = float(stage_cfg.get("lr", 1e-3))
    min_lr = float(stage_cfg.get("min_lr", base_lr * 0.1))
    weight_decay = float(stage_cfg.get("weight_decay", 1e-4))
    clip_norm = float(stage_cfg.get("clip_norm", 5.0))
    anchor_width = float(stage_cfg.get("anchor_width", 1.5))
    realign_from = int(stage_cfg.get("realign_from", 2))
    ckpt_every = int(stage_cfg.get("checkpoint_batches", 100))
    warmup_steps = int(stage_cfg.get("warmup_steps", 0))

    sig = _stage_signature(
        stage_name,
        stage_cfg,
        {
            "n_items": len(indices),
            "phones": phones,
            "profile": model.profile.to_dict(),
            "num_pdfs": model.num_pdfs,
            "seed": seed,
        },
    )

    model = model.to(device)
    model.set_freeze_bn(bool(stage_cfg.get("freeze_bn", False)))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, weight_decay=weight_decay
    )
    mfcc = TorchPoveyMFCC(num_ceps=model.profile.num_ceps).to(device)

    batches_per_epoch = (len(indices) + batch_size - 1) // batch_size
    total_steps = epochs * batches_per_epoch
    global_step = 0
    start_epoch = 0
    start_batch = 0

    if resume and ckpt_path.is_file():
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        if ckpt.get("signature") != sig:
            raise ValueError(
                f"checkpoint signature mismatch in {ckpt_path}; configuration or data changed"
            )
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        global_step = int(ckpt["global_step"])
        start_epoch = global_step // batches_per_epoch
        start_batch = global_step % batches_per_epoch
        _restore_rng_state(ckpt.get("rng_state"))
        print(
            f"[{stage_name}] Возобновление с шага {global_step}/{total_steps} "
            f"(эпоха {start_epoch + 1}, батч {start_batch})"
        )

    def _maybe_save_ckpt(b_idx: int) -> None:
        if global_step % ckpt_every == 0 or (b_idx + 1) == batches_per_epoch:
            save_checkpoint_atomic(
                ckpt_path,
                {
                    "stage": stage_name,
                    "signature": sig,
                    "global_step": global_step,
                    "profile": model.profile.to_dict(),
                    "num_pdfs": model.num_pdfs,
                    "phones": phones,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "rng_state": _capture_rng_state(),
                },
            )

    for epoch in range(start_epoch, epochs):
        order_rng = np.random.default_rng(seed + epoch * 1009)
        epoch_indices = [indices[i] for i in order_rng.permutation(len(indices))]
        refine = (epoch + 1) >= realign_from
        first_b = start_batch if epoch == start_epoch else 0

        for b in range(first_b, batches_per_epoch):
            t0 = time.perf_counter()
            batch_ids = epoch_indices[b * batch_size : (b + 1) * batch_size]
            if not batch_ids:
                global_step += 1
                _maybe_save_ckpt(b)
                continue

            raw_waves = [audio(items[i][2]) for i in batch_ids]
            batch_words = [sentences[i] for i in batch_ids]
            aug_rng = np.random.default_rng(seed + global_step * 31 + 7)
            feats, lengths, used_waves = _collate_waveforms_to_mfcc(
                mfcc, raw_waves, device, augmenter=augmenter, rng=aug_rng
            )

            model.train()
            out_scores, xent_scores = model(feats, lengths=lengths, return_xent=True)
            out_lengths = (lengths + model.subsampling - 1) // model.subsampling

            scores_np = out_scores.detach().to(device="cpu", dtype=torch.float64).numpy()
            out_lens_list = out_lengths.detach().cpu().tolist()
            targets = torch.full(
                (len(batch_ids), out_scores.shape[1]),
                -100,
                dtype=torch.long,
                device=device,
            )
            valid_utts = 0
            for idx_in_b, (words, wave_f, L_out) in enumerate(
                zip(batch_words, used_waves, out_lens_list)
            ):
                sc_i = scores_np[idx_in_b, :L_out]
                try:
                    if anchor_width > 0:
                        lbl = anchored_labels(
                            sc_i,
                            wave_f,
                            words,
                            lex,
                            anchor_width,
                            refine,
                            tree=tree,
                            phone_lm=phone_lm,
                        )
                    elif refine or tree is not None:
                        lbl, _ = viterbi(
                            sc_i,
                            transcript(words, lex, len(phones), phone_lm, tree),
                        )
                    else:
                        lbl = bootstrap(words, lex, L_out)
                except ValueError:
                    continue
                targets[idx_in_b, :L_out] = torch.as_tensor(
                    lbl, dtype=torch.long, device=device
                )
                valid_utts += 1

            if valid_utts == 0:
                global_step += 1
                _maybe_save_ckpt(b)
                continue

            loss_main = F.cross_entropy(
                out_scores.reshape(-1, model.num_pdfs),
                targets.reshape(-1),
                ignore_index=-100,
            )
            loss_xent = F.cross_entropy(
                xent_scores.reshape(-1, model.num_pdfs),
                targets.reshape(-1),
                ignore_index=-100,
            )
            loss = loss_main + 0.1 * loss_xent

            lr = _lr_for_step(base_lr, min_lr, global_step, total_steps, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm))
            optimizer.step()
            global_step += 1

            dt = time.perf_counter() - t0
            rec = {
                "stage": stage_name,
                "epoch": epoch + 1,
                "step": global_step,
                "loss": round(float(loss.item()), 5),
                "loss_main": round(float(loss_main.item()), 5),
                "loss_xent": round(float(loss_xent.item()), 5),
                "grad_norm": round(grad_norm, 4),
                "lr": lr,
                "valid_utts": valid_utts,
                "sec": round(dt, 3),
            }
            with log_path.open("a", encoding="utf8") as lf:
                lf.write(json.dumps(rec) + "\n")

            if global_step % ckpt_every == 0 or (b + 1) == batches_per_epoch:
                _maybe_save_ckpt(b)
                print(
                    f"[{stage_name}] epoch {epoch + 1}/{epochs} "
                    f"step {global_step}/{total_steps} loss={rec['loss']:.4f} "
                    f"lr={lr:.2e} ({dt:.2f}s)"
                )

    save_checkpoint_atomic(
        final_path,
        {
            "stage": stage_name,
            "signature": sig,
            "global_step": global_step,
            "profile": model.profile.to_dict(),
            "num_pdfs": model.num_pdfs,
            "phones": phones,
            "model_state": model.state_dict(),
        },
    )
    ckpt_path.unlink(missing_ok=True)
    print(f"[{stage_name}] Сохранён финальный чекпоинт: {final_path}")
    return final_path


def stage_mono(cfg: dict, base: Path, run_dir: Path, resume: bool) -> Path:
    _require_torch()
    final_path = run_dir / "mono" / "mono_final.pt"
    ckpt_path = run_dir / "mono" / "checkpoint.pt"
    if resume and final_path.is_file() and not ckpt_path.is_file() and (run_dir / "phones.json").is_file():
        print(f"[mono] Уже завершено: {final_path}")
        return final_path

    train_dir = _resolve_path(base, cfg["data"]["train_dir"])
    assert train_dir is not None
    items, sentences = _load_kaldi_items(train_dir)
    lex_path = _resolve_path(base, cfg["data"].get("lexicon"))
    phones, lex = build_training_lexicon(
        sentences, lexicon_path=lex_path, max_variants=int(cfg.get("max_variants", 2))
    )
    _atomic_write_json(run_dir / "phones.json", {"phones": phones})

    mono_cfg = cfg["mono"]
    seed = int(cfg.get("seed", 42))
    subset = _select_subset_by_hours(
        items, mono_cfg.get("max_hours"), seed=seed
    )
    model = ChainTdnnfNet(
        len(phones),
        profile=_profile_with_frontend(mono_cfg.get("profile", "mono"), cfg, "mono"),
    )
    augmenter = _make_augmenter(cfg, base, seed=seed + 1) if mono_cfg.get("augment", False) else None
    device = _select_device(cfg)
    print(
        f"[mono] Записей: {len(subset)}/{len(items)}, фонем: {len(phones)}, "
        f"параметров: {model.export_param_count()}, устройство: {device}"
    )
    return _run_ce_stage(
        "mono",
        model,
        items,
        sentences,
        subset,
        phones,
        lex,
        mono_cfg,
        run_dir,
        device,
        augmenter,
        seed=seed,
        resume=resume,
    )


def stage_align_clean(cfg: dict, base: Path, run_dir: Path, resume: bool) -> Path:
    """Акустический Data Cleaning (отсев худших 1.5% по правдоподобию на кадр) + triphone_stats.npz.

    Работает в O(1) дополнительной RAM: трифонные статистики накапливаются потоково,
    затем для 1.5% отбракованных записей их вклад вычитается повторным прогоном.
    """
    _require_torch()
    clean_dir = run_dir / "clean_train"
    stats_path = run_dir / "triphone_stats.npz"
    report_path = run_dir / "clean_report.json"
    if (
        resume
        and (clean_dir / "wav.scp").is_file()
        and (clean_dir / "text").is_file()
        and stats_path.is_file()
        and report_path.is_file()
    ):
        print(f"[align_clean] Уже выполнено: {clean_dir} и {stats_path}")
        return stats_path

    mono_final = run_dir / "mono" / "mono_final.pt"
    if not mono_final.is_file():
        raise FileNotFoundError(f"missing mono checkpoint: {mono_final}")

    ckpt = load_checkpoint(mono_final, map_location="cpu")
    phones: list[str] = ckpt["phones"]
    device = _select_device(cfg)
    model = ChainTdnnfNet(len(phones), profile=ckpt["profile"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    mfcc = TorchPoveyMFCC(num_ceps=model.profile.num_ceps).to(device)

    train_dir = _resolve_path(base, cfg["data"]["train_dir"])
    assert train_dir is not None
    items, sentences = _load_kaldi_items(train_dir)
    lex_path = _resolve_path(base, cfg["data"].get("lexicon"))
    lex = remap_lexicon_to_phones(
        sentences, phones, lexicon_path=lex_path, max_variants=int(cfg.get("max_variants", 2))
    )

    clean_cfg = cfg.get("align_clean", {})
    anchor_width = float(clean_cfg.get("anchor_width", 1.5))
    drop_fraction = float(clean_cfg.get("drop_fraction", 0.015))
    if not (0.0 <= drop_fraction < 0.5):
        raise ValueError(f"drop_fraction must be in [0, 0.5), got {drop_fraction}")

    def _align_one(wav_path: Path, words: list[str]):
        pcm = audio(wav_path)
        if len(pcm) < 400:
            raise ValueError("audio shorter than 400 samples")
        t_w = torch.from_numpy(pcm.astype(np.float32)).to(device)
        feats = mfcc(t_w)
        scores_t = model(feats)
        log_probs = F.log_softmax(scores_t, dim=-1).cpu().numpy()
        scores_np = scores_t.cpu().numpy().astype(np.float64)
        graph, state_path = anchored_labels(
            scores_np,
            pcm,
            words,
            lex,
            anchor_width,
            refine=True,
            return_states=True,
        )
        pdf_path = graph.pdf[state_path]
        avg_ll = float(log_probs[np.arange(len(pdf_path)), pdf_path].mean())
        feats_sub = feats[:: model.subsampling].cpu().numpy()
        return avg_ll, graph, state_path, feats_sub

    # Потоковый сбор статистик + лёгкие метаданные (без хранения графов и MFCC в RAM).
    scored: list[tuple[float, int, str, str, Path]] = []
    stats: dict[tuple[int, int, int], Stats] = {}
    failed = 0
    logged_errors = 0

    with torch.no_grad():
        for idx, ((uid, ref, wav_path), words) in enumerate(zip(items, sentences)):
            try:
                avg_ll, graph, state_path, feats_sub = _align_one(wav_path, words)
                accumulate_alignment(stats, graph, state_path, feats_sub)
                scored.append((avg_ll, idx, uid, ref, wav_path))
            except (KeyboardInterrupt, torch.cuda.OutOfMemoryError):
                raise
            except Exception as exc:
                failed += 1
                if logged_errors < 5:
                    print(
                        f"[align_clean][WARN] {uid}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    logged_errors += 1
            if (idx + 1) % 2000 == 0:
                print(
                    f"[align_clean] Выровнено {idx + 1}/{len(items)} "
                    f"(успешно={len(scored)}, ошибок={failed})"
                )

    if not scored:
        raise RuntimeError("align_clean: ни одна запись не прошла forced alignment")

    scored.sort(key=lambda r: r[0])
    n_drop = int(round(len(scored) * drop_fraction))
    if n_drop >= len(scored):
        n_drop = 0
    dropped = scored[:n_drop]
    kept = scored[n_drop:]
    ll_threshold = kept[0][0]

    # Вычитаем вклад отбракованных 1.5% записей из stats (быстро и без лишней RAM).
    if dropped:
        with torch.no_grad():
            for _, idx, _, _, wav_path in dropped:
                _, graph, state_path, feats_sub = _align_one(wav_path, sentences[idx])
                _subtract_alignment_stats(stats, graph, state_path, feats_sub)

    # Сначала атомарно записываем clean_train/ (wav.scp и text), затем triphone_stats.npz и clean_report.json.
    clean_dir.mkdir(parents=True, exist_ok=True)
    kept_sorted = sorted(kept, key=lambda r: r[2])
    wav_tmp = clean_dir / "wav.scp.tmp"
    txt_tmp = clean_dir / "text.tmp"
    with (
        wav_tmp.open("w", encoding="utf8", newline="\n") as fw,
        txt_tmp.open("w", encoding="utf8", newline="\n") as ft,
    ):
        for _, _, uid, ref, wav_path in kept_sorted:
            fw.write(f"{uid} {Path(wav_path).resolve()}\n")
            ft.write(f"{uid} {ref}\n")
    os.replace(wav_tmp, clean_dir / "wav.scp")
    os.replace(txt_tmp, clean_dir / "text")

    save_triphone_stats(stats_path, stats)

    report = {
        "total_input": len(items),
        "alignment_failed": failed,
        "dropped_low_ll": n_drop,
        "kept_utterances": len(kept),
        "drop_fraction": drop_fraction,
        "ll_threshold": round(ll_threshold, 5),
        "triphone_contexts": len(stats),
    }
    _atomic_write_json(report_path, report)
    print(f"[align_clean] Готово: {json.dumps(report, ensure_ascii=False)}")
    return stats_path


def stage_tree(cfg: dict, base: Path, run_dir: Path, resume: bool) -> Path:
    """Строит дерево привязки трифонов tree.json на 1400–1600 PDF с русскими фонетическими вопросами."""
    tree_path = run_dir / "tree.json"
    if resume and tree_path.is_file():
        print(f"[tree] Дерево уже существует: {tree_path}")
        return tree_path

    phones_info = json.loads((run_dir / "phones.json").read_text(encoding="utf8"))
    phones: list[str] = phones_info["phones"]
    stats = load_triphone_stats(run_dir / "triphone_stats.npz")

    tree_cfg = cfg.get("tree", {})
    max_pdfs = int(tree_cfg.get("max_pdfs", 1500))
    min_frames = int(tree_cfg.get("min_frames", 800))
    min_gain = float(tree_cfg.get("min_gain", 0.0))
    variance_floor = float(tree_cfg.get("variance_floor", 1e-4))

    raw_groups = tree_cfg.get("groups")
    if raw_groups is None:
        group_iter = RUSSIAN_PHONE_GROUPS.values()
    elif isinstance(raw_groups, dict):
        group_iter = raw_groups.values()
    else:
        group_iter = raw_groups

    phone_to_id = {p: i for i, p in enumerate(phones)}
    groups = [
        [phone_to_id[p] for p in grp if p in phone_to_id]
        for grp in group_iter
    ]
    groups = [g for g in groups if len(g) >= 2]

    tree = fit_tree(
        stats,
        len(phones),
        max_pdfs=max_pdfs,
        min_frames=min_frames,
        min_gain=min_gain,
        variance_floor=variance_floor,
        groups=groups,
    )
    _atomic_write_json(tree_path, tree)
    print(
        f"[tree] Построено дерево {tree_path}: pdf_count={tree['pdf_count']} "
        f"(цель max_pdfs={max_pdfs}, min_frames={min_frames})"
    )
    return tree_path


def _load_clean_or_raw_train(cfg: dict, base: Path, run_dir: Path):
    clean_dir = run_dir / "clean_train"
    if (clean_dir / "wav.scp").is_file() and (clean_dir / "text").is_file():
        return _load_kaldi_items(clean_dir)
    train_dir = _resolve_path(base, cfg["data"]["train_dir"])
    assert train_dir is not None
    return _load_kaldi_items(train_dir)


def stage_context_ce(cfg: dict, base: Path, run_dir: Path, resume: bool) -> Path:
    """Этап 5а: прогрев контекстной TDNN-F (2 эпохи CE на 1500 PDF)."""
    _require_torch()
    final_path = run_dir / "context_ce" / "context_ce_final.pt"
    ckpt_path = run_dir / "context_ce" / "checkpoint.pt"
    if resume and final_path.is_file() and not ckpt_path.is_file():
        print(f"[context_ce] Уже завершено: {final_path}")
        return final_path

    phones = json.loads((run_dir / "phones.json").read_text(encoding="utf8"))["phones"]
    tree = json.loads((run_dir / "tree.json").read_text(encoding="utf8"))
    items, sentences = _load_clean_or_raw_train(cfg, base, run_dir)
    lex_path = _resolve_path(base, cfg["data"].get("lexicon"))
    lex = remap_lexicon_to_phones(
        sentences, phones, lexicon_path=lex_path, max_variants=int(cfg.get("max_variants", 2))
    )
    phone_lm = estimate_phone_bigram(
        sentences, lex, len(phones), float(cfg.get("phone_lm_smoothing", 1.0))
    )

    ce_cfg = cfg["context_ce"]
    seed = int(cfg.get("seed", 42))
    model = ChainTdnnfNet(
        tree["pdf_count"],
        profile=_profile_with_frontend(cfg.get("model", "large"), cfg, "large"),
    )
    augmenter = _make_augmenter(cfg, base, seed=seed + 10) if ce_cfg.get("augment", True) else None
    device = _select_device(cfg)
    print(
        f"[context_ce] Записей: {len(items)}, PDF: {tree['pdf_count']}, "
        f"экспортируемых параметров: {model.export_param_count()}, устройство: {device}"
    )
    return _run_ce_stage(
        "context_ce",
        model,
        items,
        sentences,
        list(range(len(items))),
        phones,
        lex,
        ce_cfg,
        run_dir,
        device,
        augmenter,
        seed=seed + 100,
        resume=resume,
        tree=tree,
        phone_lm=phone_lm,
    )


def stage_calib_bn(cfg: dict, base: Path, run_dir: Path, resume: bool) -> Path:
    """Этап 5б: послойная калибровка running mean/var всех BatchNorm по чистой речи."""
    _require_torch()
    out_path = run_dir / "context_bn_calib.pt"
    if resume and out_path.is_file():
        print(f"[calib_bn] Калиброванный чекпоинт уже существует: {out_path}")
        return out_path

    src_ckpt = run_dir / "context_ce" / "context_ce_final.pt"
    if not src_ckpt.is_file():
        raise FileNotFoundError(f"missing context_ce checkpoint: {src_ckpt}")

    ckpt = load_checkpoint(src_ckpt, map_location="cpu")
    device = _select_device(cfg)
    model = ChainTdnnfNet(ckpt["num_pdfs"], profile=ckpt["profile"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    mfcc = TorchPoveyMFCC(num_ceps=model.profile.num_ceps).to(device)

    items, _ = _load_clean_or_raw_train(cfg, base, run_dir)
    calib_cfg = cfg.get("calib_bn", {})
    max_utts = int(calib_cfg.get("max_utterances", 2000))
    batch_size = int(calib_cfg.get("batch_size", 32))
    seed = int(cfg.get("seed", 42))

    rng = np.random.default_rng(seed + 505)
    chosen = rng.permutation(len(items))[: min(max_utts, len(items))]

    # Считаем чистые MFCC на device (совпадает с mfcc.device) и складываем батчи в CPU RAM.
    clean_batches: list[tuple["torch.Tensor", "torch.Tensor"]] = []
    with torch.no_grad():
        for start in range(0, len(chosen), batch_size):
            batch_ids = chosen[start : start + batch_size]
            waves = [audio(items[int(i)][2]) for i in batch_ids]
            feats, lengths, _ = _collate_waveforms_to_mfcc(
                mfcc, waves, device=device, augmenter=None
            )
            clean_batches.append((feats.cpu(), lengths.cpu()))

    print(
        f"[calib_bn] Послойная калибровка {len(model.bn_modules())} BN-слоёв "
        f"на {len(chosen)} чистых записях ({len(clean_batches)} батчей)..."
    )
    model.calibrate_bn(clean_batches, device=device)

    save_checkpoint_atomic(
        out_path,
        {
            "stage": "calib_bn",
            "profile": model.profile.to_dict(),
            "num_pdfs": model.num_pdfs,
            "phones": ckpt["phones"],
            "model_state": model.state_dict(),
        },
    )
    print(f"[calib_bn] Сохранено: {out_path}")
    return out_path


def stage_context_lfmmi(cfg: dict, base: Path, run_dir: Path, resume: bool) -> Path:
    """Этап 5в: обучение Chain LF-MMI + 0.1*xent + L2 с замороженным BatchNorm и --resume."""
    _require_torch()
    stage_dir = run_dir / "context_lfmmi"
    stage_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = stage_dir / "checkpoint.pt"
    final_path = run_dir / "context_final.pt"
    log_path = stage_dir / "metrics.jsonl"

    if resume and final_path.is_file() and not ckpt_path.is_file():
        print(f"[context_lfmmi] Финальный чекпоинт уже существует: {final_path}")
        return final_path

    if not resume:
        ckpt_path.unlink(missing_ok=True)
        final_path.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)

    phones = json.loads((run_dir / "phones.json").read_text(encoding="utf8"))["phones"]
    tree = json.loads((run_dir / "tree.json").read_text(encoding="utf8"))
    items, sentences = _load_clean_or_raw_train(cfg, base, run_dir)
    if not items:
        raise ValueError("context_lfmmi: empty training corpus")
    lex_path = _resolve_path(base, cfg["data"].get("lexicon"))
    lex = remap_lexicon_to_phones(
        sentences, phones, lexicon_path=lex_path, max_variants=int(cfg.get("max_variants", 2))
    )

    phone_lm = estimate_phone_bigram(
        sentences, lex, len(phones), float(cfg.get("phone_lm_smoothing", 1.0))
    )
    den_graph = context_loop(lex, len(phones), tree, phone_lm)

    lfmmi_cfg = cfg["context_lfmmi"]
    epochs = int(lfmmi_cfg.get("epochs", 6))
    batch_size = int(lfmmi_cfg.get("batch_size", 16))
    base_lr = float(lfmmi_cfg.get("lr", 3e-4))
    min_lr = float(lfmmi_cfg.get("min_lr", 3e-5))
    weight_decay = float(lfmmi_cfg.get("weight_decay", 1e-4))
    clip_norm = float(lfmmi_cfg.get("clip_norm", 5.0))
    ckpt_every = int(lfmmi_cfg.get("checkpoint_batches", 100))
    warmup_steps = int(lfmmi_cfg.get("warmup_steps", 100))
    xent_weight = float(lfmmi_cfg.get("xent_weight", 0.1))
    l2_regularize = float(lfmmi_cfg.get("l2_regularize", 5e-5))
    l2_mode = str(lfmmi_cfg.get("l2_mode", "sum"))
    num_workers = int(lfmmi_cfg.get("num_workers", 4))
    seed = int(cfg.get("seed", 42))

    init_ckpt_path = run_dir / "context_bn_calib.pt"
    if not init_ckpt_path.is_file():
        raise FileNotFoundError(
            f"missing calibrated BN checkpoint {init_ckpt_path}; run --stage calib_bn first"
        )
    init_ckpt = load_checkpoint(init_ckpt_path, map_location="cpu")

    device = _select_device(cfg)
    model = ChainTdnnfNet(
        tree["pdf_count"], profile=init_ckpt["profile"]
    ).to(device)
    model.load_state_dict(init_ckpt["model_state"])
    model.set_freeze_bn(True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, weight_decay=weight_decay
    )
    mfcc = TorchPoveyMFCC(num_ceps=model.profile.num_ceps).to(device)
    augmenter = (
        _make_augmenter(cfg, base, seed=seed + 20)
        if lfmmi_cfg.get("augment", True)
        else None
    )

    sig = _stage_signature(
        "context_lfmmi",
        lfmmi_cfg,
        {
            "n_items": len(items),
            "phones": phones,
            "num_pdfs": tree["pdf_count"],
            "profile": model.profile.to_dict(),
            "seed": seed,
        },
    )

    batches_per_epoch = (len(items) + batch_size - 1) // batch_size
    total_steps = epochs * batches_per_epoch
    global_step = 0
    start_epoch = 0
    start_batch = 0

    if resume and ckpt_path.is_file():
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        if ckpt.get("signature") != sig:
            raise ValueError(f"checkpoint signature mismatch in {ckpt_path}")
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        model.set_freeze_bn(True)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        global_step = int(ckpt["global_step"])
        start_epoch = global_step // batches_per_epoch
        start_batch = global_step % batches_per_epoch
        _restore_rng_state(ckpt.get("rng_state"))
        print(
            f"[context_lfmmi] Возобновление с шага {global_step}/{total_steps} "
            f"(эпоха {start_epoch + 1}, батч {start_batch})"
        )

    def _maybe_save_ckpt(b_idx: int) -> None:
        if global_step % ckpt_every == 0 or (b_idx + 1) == batches_per_epoch:
            save_checkpoint_atomic(
                ckpt_path,
                {
                    "stage": "context_lfmmi",
                    "signature": sig,
                    "global_step": global_step,
                    "profile": model.profile.to_dict(),
                    "num_pdfs": model.num_pdfs,
                    "phones": phones,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "rng_state": _capture_rng_state(),
                },
            )

    criterion = ChainLFMMICriterion(
        den_graph,
        xent_weight=xent_weight,
        l2_regularize=l2_regularize,
        l2_mode=l2_mode,
        num_workers=num_workers,
    ).to(device)

    try:
        for epoch in range(start_epoch, epochs):
            order_rng = np.random.default_rng(seed + 10000 + epoch * 1009)
            epoch_order = order_rng.permutation(len(items))
            first_b = start_batch if epoch == start_epoch else 0

            for b in range(first_b, batches_per_epoch):
                t0 = time.perf_counter()
                batch_ids = [
                    int(i) for i in epoch_order[b * batch_size : (b + 1) * batch_size]
                ]
                if not batch_ids:
                    global_step += 1
                    _maybe_save_ckpt(b)
                    continue

                raw_waves = [audio(items[i][2]) for i in batch_ids]
                batch_words = [sentences[i] for i in batch_ids]
                aug_rng = np.random.default_rng(seed + 50000 + global_step * 37)
                feats, lengths, _ = _collate_waveforms_to_mfcc(
                    mfcc, raw_waves, device, augmenter=augmenter, rng=aug_rng
                )
                out_lengths = (lengths + model.subsampling - 1) // model.subsampling

                keep_idx: list[int] = []
                num_graphs = []
                out_lens_cpu = out_lengths.detach().cpu().tolist()
                for k, (words, L_out) in enumerate(zip(batch_words, out_lens_cpu)):
                    min_phones = sum(min(len(p) for p in lex[w]) for w in words)
                    if L_out < min_phones:
                        continue
                    keep_idx.append(k)
                    num_graphs.append(
                        transcript(words, lex, len(phones), phone_lm, tree)
                    )

                if not keep_idx:
                    global_step += 1
                    _maybe_save_ckpt(b)
                    continue

                if len(keep_idx) < len(batch_ids):
                    sel = torch.tensor(keep_idx, dtype=torch.long, device=device)
                    feats = feats.index_select(0, sel)
                    lengths = lengths.index_select(0, sel)
                    out_lengths = out_lengths.index_select(0, sel)

                model.train()
                model.set_freeze_bn(True)
                out_scores, xent_scores = model(
                    feats, lengths=lengths, return_xent=True
                )
                loss, metrics = criterion(
                    out_scores, out_lengths, num_graphs, xent_scores=xent_scores
                )

                lr = _lr_for_step(base_lr, min_lr, global_step, total_steps, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
                )
                optimizer.step()
                global_step += 1

                dt = time.perf_counter() - t0
                rec = {
                    "stage": "context_lfmmi",
                    "epoch": epoch + 1,
                    "step": global_step,
                    **{k: round(v, 5) for k, v in metrics.items()},
                    "grad_norm": round(grad_norm, 4),
                    "lr": lr,
                    "batch_used": len(keep_idx),
                    "sec": round(dt, 3),
                }
                with log_path.open("a", encoding="utf8") as lf:
                    lf.write(json.dumps(rec) + "\n")

                if global_step % ckpt_every == 0 or (b + 1) == batches_per_epoch:
                    _maybe_save_ckpt(b)
                    print(
                        f"[context_lfmmi] epoch {epoch + 1}/{epochs} "
                        f"step {global_step}/{total_steps} "
                        f"lfmmi={metrics['lfmmi']:.4f} xent={metrics.get('xent', 0.0):.4f} "
                        f"lr={lr:.2e} ({dt:.2f}s)"
                    )
    finally:
        criterion.close()

    save_checkpoint_atomic(
        final_path,
        {
            "stage": "context_lfmmi",
            "signature": sig,
            "global_step": global_step,
            "profile": model.profile.to_dict(),
            "num_pdfs": model.num_pdfs,
            "phones": phones,
            "model_state": model.state_dict(),
        },
    )
    ckpt_path.unlink(missing_ok=True)
    print(f"[context_lfmmi] Сохранён финальный чекпоинт: {final_path}")
    return final_path


def run_pipeline(config_path: str | Path, stage_arg: str, resume: bool = False) -> None:
    cfg_path = Path(config_path).resolve()
    base = cfg_path.parent
    cfg = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    run_dir = _resolve_path(base, cfg["run_dir"])
    assert run_dir is not None
    run_dir.mkdir(parents=True, exist_ok=True)

    stages = parse_stages(stage_arg)
    dispatch = {
        "mono": stage_mono,
        "align_clean": stage_align_clean,
        "tree": stage_tree,
        "context_ce": stage_context_ce,
        "calib_bn": stage_calib_bn,
        "context_lfmmi": stage_context_lfmmi,
    }
    for stage_name in stages:
        print(f"=== Стадия: {stage_name} (resume={resume}) ===")
        dispatch[stage_name](cfg, base, run_dir, resume)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Оркестратор GPU-обучения TDNN-F + Chain LF-MMI (Этапы 3–5)"
    )
    p.add_argument("--config", required=True, help="Путь к JSON-конфигу обучения")
    p.add_argument(
        "--stage",
        default="all",
        help="Стадия или список стадий через запятую: mono, align_clean, tree, context_ce, calib_bn, context_lfmmi, all",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Возобновить с последнего атомарного чекпоинта",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    run_pipeline(args.config, args.stage, resume=args.resume)


if __name__ == "__main__":
    main()
