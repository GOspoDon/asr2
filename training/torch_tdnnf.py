"""GPU-реализация Povey MFCC-40, аугментаций на лету, Chain TDNN-F и экспорта в ruasr2.

Модуль предназначен для изолированного окружения обучения ``.venv-train`` (с PyTorch).
Аудио-аугментатор ``AudioAugmenter`` также может использоваться независимо на CPU/NumPy.
"""

from __future__ import annotations

import json
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve, resample_poly

from ruasr2.frontend import N_MELS, delta_desc, input_dim, validate_frontend_dims

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - в боевом .venv без PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch не установлен. Запускайте GPU-модули из окружения .venv-train."
        )


# ----------------------------------------------------------------------------- Профили архитектуры

INPUT_DELTA_DESC = delta_desc(2)

NARROW_BLOCK = ((-1, 0), (0, 1))
WIDE_BLOCK = ((-3, 0), (0, 3))
LOCAL_BLOCK = ((0,), (0,))
CAUSAL_BLOCK = ((-3, 0), (0,))


def make_tdnnf_blocks(num_blocks: int, scheme: str = "large"):
    """Строит стек TDNN-F блоков для скрининга глубины и временных сдвигов."""
    n = int(num_blocks)
    if n < 4:
        raise ValueError(f"num_blocks must be >= 4, got {n}")
    scheme = str(scheme)
    if scheme == "narrow":
        return tuple(NARROW_BLOCK for _ in range(n))
    if scheme == "wide":
        blocks = [NARROW_BLOCK]
        blocks.extend(WIDE_BLOCK for _ in range(max(0, n - 4)))
        blocks.append(LOCAL_BLOCK)
        while len(blocks) < n:
            blocks.append(CAUSAL_BLOCK)
        return tuple(blocks[:n])
    if scheme == "causal":
        n_causal = min(6, n - 1)
        head = n - n_causal
        blocks = []
        for i in range(head):
            if i == head - 1:
                blocks.append(LOCAL_BLOCK)
            elif i < 3:
                blocks.append(NARROW_BLOCK)
            else:
                blocks.append(WIDE_BLOCK)
        blocks.extend(CAUSAL_BLOCK for _ in range(n_causal))
        return tuple(blocks)
    if scheme != "large":
        raise ValueError(f"unknown stride scheme {scheme!r}")
    if n == 10:
        return LARGE_TDNNF_BLOCKS
    # Тот же принцип, что у large: ранние ±1, локальный блок, ±3, хвост полукаузальный.
    n_early = max(2, n // 3)
    n_causal = max(2, n // 3)
    n_wide = n - n_early - 1 - n_causal
    if n_wide < 1:
        n_wide = 1
        n_causal = n - n_early - 1 - n_wide
    blocks = [NARROW_BLOCK] * n_early
    blocks.append(LOCAL_BLOCK)
    blocks.extend(WIDE_BLOCK for _ in range(n_wide))
    blocks.extend(CAUSAL_BLOCK for _ in range(n_causal))
    if len(blocks) != n:
        raise RuntimeError(f"block layout size {len(blocks)} != {n}")
    return tuple(blocks)

# Каждый блок: (lin_offsets, aff_offsets)
LARGE_TDNNF_BLOCKS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
    ((-1, 0), (0, 1)),  # tdnnf2
    ((-1, 0), (0, 1)),  # tdnnf3
    ((-1, 0), (0, 1)),  # tdnnf4
    ((0,), (0,)),       # tdnnf5
    ((-3, 0), (0, 3)),  # tdnnf6
    ((-3, 0), (0, 3)),  # tdnnf7
    ((-3, 0), (0, 3)),  # tdnnf8
    ((-3, 0), (0,)),    # tdnnf9  (полукаузальный)
    ((-3, 0), (0,)),    # tdnnf10 (полукаузальный)
    ((-3, 0), (0,)),    # tdnnf11 (полукаузальный)
)

MONO_TDNNF_BLOCKS: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...] = (
    ((-1, 0), (0, 1)),  # tdnnf2
    ((-2, 0), (0, 2)),  # tdnnf3
    ((-3, 0), (0, 3)),  # tdnnf4
    ((-3, 0), (0,)),    # tdnnf5
)


@dataclass(frozen=True)
class TdnnfProfile:
    name: str
    width: int
    rank: int
    bypass_scale: float
    blocks: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
    prefinal_dim: int  # 0 => без prefinal-проекции (прямая голова width -> num_pdfs)
    subsampling: int = 3
    num_ceps: int = 40
    delta_order: int = 2

    @property
    def feat_dim(self) -> int:
        return input_dim(self.num_ceps, self.delta_order)

    @property
    def left_context(self) -> int:
        # Кадры от дельт входа + сумма левых сдвигов всех блоков.
        total = int(self.delta_order)
        for lin_o, aff_o in self.blocks:
            total += max(0, -min(lin_o)) + max(0, -min(aff_o))
        return total

    @property
    def right_context(self) -> int:
        # Кадры от дельт входа + сумма правых сдвигов всех блоков.
        total = int(self.delta_order)
        for lin_o, aff_o in self.blocks:
            total += max(0, max(lin_o)) + max(0, max(aff_o))
        return total

    def to_dict(self) -> dict:
        return {
            "profile": self.name,
            "width": self.width,
            "rank": self.rank,
            "bypass_scale": self.bypass_scale,
            "blocks": [[list(a), list(b)] for a, b in self.blocks],
            "prefinal_dim": self.prefinal_dim,
            "subsampling": self.subsampling,
            "num_ceps": self.num_ceps,
            "delta_order": self.delta_order,
        }


PROFILES: dict[str, TdnnfProfile] = {
    "mono": TdnnfProfile(
        name="mono",
        width=192,
        rank=48,
        bypass_scale=0.75,
        blocks=MONO_TDNNF_BLOCKS,
        prefinal_dim=0,
    ),
    "large": TdnnfProfile(
        name="large",
        width=512,
        rank=96,
        bypass_scale=0.75,
        blocks=LARGE_TDNNF_BLOCKS,
        prefinal_dim=192,
    ),
}


def resolve_profile(profile: str | TdnnfProfile | dict) -> TdnnfProfile:
    if isinstance(profile, TdnnfProfile):
        return profile
    if isinstance(profile, str):
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile!r}, expected {list(PROFILES)}")
        return PROFILES[profile]
    if isinstance(profile, dict):
        name = str(profile.get("profile", "large"))
        base_ref = PROFILES.get(name, PROFILES["large"])
        if "blocks" in profile:
            blocks = tuple(
                (tuple(int(x) for x in a), tuple(int(x) for x in b))
                for a, b in profile["blocks"]
            )
        else:
            blocks = base_ref.blocks
        num_ceps, delta_order = validate_frontend_dims(
            profile.get("num_ceps", getattr(base_ref, "num_ceps", 40)),
            profile.get("delta_order", getattr(base_ref, "delta_order", 2)),
        )
        if "blocks" not in profile and (
            "num_blocks" in profile or "stride_scheme" in profile
        ):
            blocks = make_tdnnf_blocks(
                int(profile.get("num_blocks", len(base_ref.blocks))),
                str(profile.get("stride_scheme", "large")),
            )
        return TdnnfProfile(
            name=name,
            width=int(profile.get("width", base_ref.width)),
            rank=int(profile.get("rank", base_ref.rank)),
            bypass_scale=float(profile.get("bypass_scale", base_ref.bypass_scale)),
            blocks=blocks,
            prefinal_dim=int(profile.get("prefinal_dim", base_ref.prefinal_dim)),
            subsampling=int(profile.get("subsampling", 3)),
            num_ceps=num_ceps,
            delta_order=delta_order,
        )
    raise TypeError(f"unsupported profile spec: {type(profile)}")


# ----------------------------------------------------------------------------- Аугментации на лету


def apply_spec_augment(
    feats,
    lengths=None,
    rng: np.random.Generator | None = None,
    num_freq_masks: int = 2,
    max_freq_width: int = 6,
    num_time_masks: int = 2,
    max_time_width: int = 15,
    max_time_ratio: float = 0.2,
):
    """SpecAugment по MFCC-40 с учётом реальных длин записей ``lengths``.

    Поддерживает ``np.ndarray`` и ``torch.Tensor`` форм ``(T, 40)`` и ``(B, T, 40)``.
    Маскированные области заполняются поканальным средним по валидной части записи
    ``[:L_b]``, чтобы не искажать статистики входного BatchNorm(120) нулями паддинга.
    """
    gen = rng if rng is not None else np.random.default_rng()
    is_torch = torch is not None and isinstance(feats, torch.Tensor)

    if is_torch:
        out = feats.clone()
        squeeze = out.ndim == 2
        if squeeze:
            out = out.unsqueeze(0)
        B, T, F_dim = out.shape
        if lengths is None:
            len_list = [T] * B
        elif isinstance(lengths, torch.Tensor):
            len_list = [int(x) for x in lengths.detach().cpu().reshape(-1).tolist()]
        else:
            len_list = [int(x) for x in np.asarray(lengths).reshape(-1).tolist()]
        if len(len_list) != B:
            raise ValueError(f"lengths size {len(len_list)} != batch size {B}")

        for b in range(B):
            L = max(0, min(len_list[b], T))
            if L == 0:
                continue
            fill_val = out[b, :L, :].mean(dim=0, keepdim=True)  # (1, F)
            if num_freq_masks > 0 and max_freq_width > 0 and F_dim > 0:
                n_f = int(gen.integers(1, max(2, num_freq_masks + 1)))
                f_hi = min(max_freq_width, F_dim)
                for _ in range(n_f):
                    w = int(gen.integers(1, f_hi + 1))
                    f0 = int(gen.integers(0, max(1, F_dim - w + 1)))
                    out[b, :L, f0 : f0 + w] = fill_val[:, f0 : f0 + w]
            t_cap = min(max_time_width, int(L * max_time_ratio))
            if L > 2 and num_time_masks > 0 and t_cap >= 1:
                for _ in range(num_time_masks):
                    w = int(gen.integers(1, t_cap + 1))
                    t0 = int(gen.integers(0, max(1, L - w + 1)))
                    out[b, t0 : t0 + w, :] = fill_val
        return out.squeeze(0) if squeeze else out

    arr = np.array(feats, copy=True)
    squeeze = arr.ndim == 2
    if squeeze:
        arr = arr[None, :, :]
    B, T, F_dim = arr.shape
    if lengths is None:
        len_list = [T] * B
    else:
        len_list = [int(x) for x in np.asarray(lengths).reshape(-1).tolist()]
    if len(len_list) != B:
        raise ValueError(f"lengths size {len(len_list)} != batch size {B}")

    for b in range(B):
        L = max(0, min(len_list[b], T))
        if L == 0:
            continue
        fill_val = arr[b, :L, :].mean(axis=0, keepdims=True)
        if num_freq_masks > 0 and max_freq_width > 0 and F_dim > 0:
            n_f = int(gen.integers(1, max(2, num_freq_masks + 1)))
            f_hi = min(max_freq_width, F_dim)
            for _ in range(n_f):
                w = int(gen.integers(1, f_hi + 1))
                f0 = int(gen.integers(0, max(1, F_dim - w + 1)))
                arr[b, :L, f0 : f0 + w] = fill_val[:, f0 : f0 + w]
        t_cap = min(max_time_width, int(L * max_time_ratio))
        if L > 2 and num_time_masks > 0 and t_cap >= 1:
            for _ in range(num_time_masks):
                w = int(gen.integers(1, t_cap + 1))
                t0 = int(gen.integers(0, max(1, L - w + 1)))
                arr[b, t0 : t0 + w, :] = fill_val
    return arr[0] if squeeze else arr


class AudioAugmenter:
    """Аугментации на лету для PCM16 16 кГц (без серверных шумодавов).

    Поддерживает:
      - 3-way speed perturbation (0.9x, 1.0x, 1.1x);
      - свёртку с комнатной RIR (p=0.35);
      - подмешивание фонового шума с SNR 10..25 дБ (p=0.5);
      - случайное усиление громкости (-12..+6 дБ);
      - SpecAugment по MFCC-40 (1–2 частотные маски до 6 полос + 2 временные до 15 кадров).
    """

    def __init__(
        self,
        rirs_noises_dir: str | Path | None = None,
        speed_factors: tuple[float, ...] = (0.9, 1.0, 1.1),
        rir_prob: float = 0.35,
        noise_prob: float = 0.5,
        snr_db_range: tuple[float, float] = (10.0, 25.0),
        gain_db_range: tuple[float, float] = (-12.0, 6.0),
        spec_augment: bool = True,
        seed: int = 42,
    ):
        self.speed_factors = tuple(float(f) for f in speed_factors)
        if any(f <= 0.0 for f in self.speed_factors):
            raise ValueError("speed_factors must be positive")
        self.rir_prob = float(rir_prob)
        self.noise_prob = float(noise_prob)
        self.snr_db_range = (float(snr_db_range[0]), float(snr_db_range[1]))
        self.gain_db_range = (float(gain_db_range[0]), float(gain_db_range[1]))
        self.spec_augment = bool(spec_augment)
        self.rng = np.random.default_rng(seed)
        self._warned_io_error = False

        self.rir_paths: list[Path] = []
        self.noise_paths: list[Path] = []
        if rirs_noises_dir is not None:
            root = Path(rirs_noises_dir)
            rir_list = root / "rir_list.txt"
            noise_list = root / "noise_list.txt"
            if rir_list.is_file():
                self.rir_paths = [
                    root / line.strip()
                    for line in rir_list.read_text(encoding="utf8").splitlines()
                    if line.strip() and (root / line.strip()).is_file()
                ]
            if noise_list.is_file():
                self.noise_paths = [
                    root / line.strip()
                    for line in noise_list.read_text(encoding="utf8").splitlines()
                    if line.strip() and (root / line.strip()).is_file()
                ]

    @staticmethod
    def _read_mono_16k(path: Path) -> np.ndarray:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != 16000:
            g = math.gcd(16000, int(sr))
            data = resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)
        return data

    def perturb_speed(
        self,
        samples: np.ndarray,
        factor: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Изменяет скорость речи: 0.9x -> длиннее на 10/9, 1.1x -> короче на 10/11."""
        gen = rng if rng is not None else self.rng
        if factor is None:
            factor = float(self.speed_factors[int(gen.integers(0, len(self.speed_factors)))])
        if factor <= 0.0:
            raise ValueError(f"speed factor must be positive, got {factor}")
        if abs(factor - 1.0) < 1e-6:
            return samples
        down = max(1, int(round(factor * 100)))
        up = 100
        g = math.gcd(up, down)
        return resample_poly(samples, up // g, down // g).astype(np.float32, copy=False)

    def apply_rir(self, samples: np.ndarray, rir: np.ndarray) -> np.ndarray:
        rir = np.asarray(rir, dtype=np.float32)
        norm = float(np.sqrt(np.sum(rir * rir)))
        if norm < 1e-8:
            return samples
        rir = rir / norm
        peak = int(np.argmax(np.abs(rir)))
        conv = fftconvolve(samples, rir, mode="full").astype(np.float32)
        end = peak + len(samples)
        if end <= len(conv):
            return conv[peak:end]
        return conv[: len(samples)]

    def mix_noise(
        self,
        samples: np.ndarray,
        noise: np.ndarray,
        snr_db: float,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        if len(noise) == 0:
            return samples
        gen = rng if rng is not None else self.rng
        if len(noise) < len(samples):
            reps = (len(samples) + len(noise) - 1) // len(noise)
            seg = np.tile(noise, reps)[: len(samples)]
        else:
            start = int(gen.integers(0, len(noise) - len(samples) + 1))
            seg = noise[start : start + len(samples)]
        sig_rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        noise_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
        if sig_rms < 1e-8 or noise_rms < 1e-8:
            return samples
        target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        return (samples + seg * (target_noise_rms / noise_rms)).astype(np.float32)

    def augment_waveform(
        self, pcm16: np.ndarray, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """Применяет случайную цепочку waveform-аугментаций и возвращает float32 в шкале PCM16."""
        gen = rng if rng is not None else self.rng
        x = np.asarray(pcm16, dtype=np.float32) / 32768.0

        # 1. 3-way speed perturbation
        if self.speed_factors:
            factor = float(self.speed_factors[int(gen.integers(0, len(self.speed_factors)))])
            if abs(factor - 1.0) >= 1e-6:
                x = self.perturb_speed(x, factor=factor, rng=gen)

        # 2. Комнатная реверберация (RIR)
        if self.rir_paths and gen.random() < self.rir_prob:
            rir_path = self.rir_paths[int(gen.integers(0, len(self.rir_paths)))]
            try:
                x = self.apply_rir(x, self._read_mono_16k(rir_path))
            except Exception as exc:
                if not self._warned_io_error:
                    warnings.warn(f"RIR read error ({rir_path}): {exc}", RuntimeWarning)
                    self._warned_io_error = True

        # 3. Фоновый шум (SNR 10..25 дБ)
        if self.noise_paths and gen.random() < self.noise_prob:
            noise_path = self.noise_paths[int(gen.integers(0, len(self.noise_paths)))]
            try:
                snr_db = float(gen.uniform(self.snr_db_range[0], self.snr_db_range[1]))
                x = self.mix_noise(x, self._read_mono_16k(noise_path), snr_db, rng=gen)
            except Exception as exc:
                if not self._warned_io_error:
                    warnings.warn(f"Noise read error ({noise_path}): {exc}", RuntimeWarning)
                    self._warned_io_error = True

        # 4. Случайная громкость (-12..+6 дБ)
        gain_db = float(gen.uniform(self.gain_db_range[0], self.gain_db_range[1]))
        x = x * float(10.0 ** (gain_db / 20.0))

        # Клиппинг в диапазон PCM16 (в единицах PCM16, совместимо с MFCC)
        return np.clip(x * 32768.0, -32768.0, 32767.0).astype(np.float32)

    def augment_features(
        self, feats, lengths=None, rng: np.random.Generator | None = None
    ):
        if not self.spec_augment:
            return feats
        return apply_spec_augment(
            feats, lengths=lengths, rng=rng if rng is not None else self.rng
        )


# ----------------------------------------------------------------------------- PyTorch-модули

if torch is not None:

    def _clamp_offset_tensor(x: torch.Tensor, offset: int) -> torch.Tensor:
        """Точный аналог ruasr2.nnet.clamp_offset для тензора (B, T, C)."""
        if offset == 0:
            return x
        T = x.shape[1]
        idx = torch.clamp(
            torch.arange(T, device=x.device, dtype=torch.long) + int(offset),
            0,
            T - 1,
        )
        return x.index_select(1, idx)

    def _compute_input_deltas(x: torch.Tensor, delta_order: int = 2) -> torch.Tensor:
        """Локальные временные разности до заданного порядка (1-в-1 с delta_desc)."""
        _, delta_order = validate_frontend_dims(40, delta_order)
        if delta_order == 0:
            return x
        d1 = _clamp_offset_tensor(-x, -1) + _clamp_offset_tensor(x, 1)
        if delta_order == 1:
            return torch.cat((x, d1), dim=-1)
        d2 = _clamp_offset_tensor(x, -2) + (_clamp_offset_tensor(x, 2) + (-2.0 * x))
        return torch.cat((x, d1, d2), dim=-1)

    class TorchPoveyMFCC(nn.Module):
        """Точная GPU-реализация ruasr2.runtime.MFCC."""

        def __init__(self, num_ceps: int = 40):
            super().__init__()
            self.num_ceps, _ = validate_frontend_dims(num_ceps, 2)
            window = (np.hanning(400) ** 0.85).astype(np.float32)

            def mel(val):
                return 1127.0 * np.log1p(val / 700.0)

            centers = np.linspace(mel(20.0), mel(7600.0), N_MELS + 2)
            freq = mel(np.arange(257) * 16000.0 / 512.0)
            bank = np.maximum(
                0.0, 1.0 - np.abs(freq[:, None] - centers[1:-1]) / np.diff(centers)[0]
            ).astype(np.float32)
            mel_idx = np.arange(N_MELS)
            cep_idx = np.arange(self.num_ceps)
            dct = np.cos(np.pi / N_MELS * (mel_idx[:, None] + 0.5) * cep_idx) * np.sqrt(
                2.0 / N_MELS
            )
            dct[:, 0] /= np.sqrt(2.0)
            dct = (dct * (1.0 + 11.0 * np.sin(np.pi * cep_idx / 22.0))).astype(np.float32)

            self.register_buffer("window", torch.from_numpy(window))
            self.register_buffer("bank", torch.from_numpy(bank))
            self.register_buffer("dct", torch.from_numpy(dct))
            self.eps = float(np.finfo(np.float32).eps)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """x: (N,) или (B, N) в единицах PCM16 -> (T, C) или (B, T, C) float32."""
            # Всегда отключаем autocast: мощность спектра в PCM16 достигает ~1e14 (> fp16 max).
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.to(dtype=torch.float32)
                squeeze = xf.ndim == 1
                if squeeze:
                    xf = xf.unsqueeze(0)
                if xf.shape[-1] < 400:
                    raise ValueError(
                        f"input too short for MFCC frame: {xf.shape[-1]} < 400"
                    )
                frames = xf.unfold(-1, 400, 160)  # (B, T, 400)
                a = frames - frames.mean(dim=-1, keepdim=True)
                a_pre = torch.empty_like(a)
                a_pre[..., 0] = a[..., 0] * 0.03
                a_pre[..., 1:] = a[..., 1:] - 0.97 * a[..., :-1]
                spec = torch.fft.rfft(a_pre * self.window, n=512, dim=-1)
                power = spec.real * spec.real + spec.imag * spec.imag
                energy = torch.matmul(power, self.bank)
                mfcc = torch.matmul(
                    torch.log(torch.clamp(energy, min=self.eps)), self.dct
                )
                return mfcc.squeeze(0) if squeeze else mfcc

    class FixedBatchNorm(nn.Module):
        """BatchNorm без affine (1-в-1 с <BatchNormComponent> в ruasr2/nnet.py).

        Поддерживает:
          - маску валидных кадров ``mask`` (B, T) для исключения паддинга;
          - заморозку статистик ``frozen=True`` (Этап 5в LF-MMI);
          - точную калибровку по алгоритму Chan/Welford в float64 (Этап 5б calib_bn);
          - безопасные fp32-редукции под AMP.
        """

        def __init__(
            self,
            dim: int,
            eps: float = 1e-3,
            target_rms: float = 1.0,
            momentum: float = 0.1,
        ):
            super().__init__()
            self.dim = int(dim)
            self.eps = float(eps)
            self.target_rms = float(target_rms)
            self.momentum = float(momentum)
            self.frozen = False
            self.calibrate_mode = False
            self.register_buffer("running_mean", torch.zeros(dim, dtype=torch.float32))
            self.register_buffer("running_var", torch.ones(dim, dtype=torch.float32))
            self._calib_count = 0
            self._calib_mean: torch.Tensor | None = None
            self._calib_m2: torch.Tensor | None = None

        def start_calibration(self) -> None:
            self.calibrate_mode = True
            self.frozen = False
            self._calib_count = 0
            self._calib_mean = torch.zeros(
                self.dim, dtype=torch.float64, device=self.running_mean.device
            )
            self._calib_m2 = torch.zeros(
                self.dim, dtype=torch.float64, device=self.running_var.device
            )

        def _accumulate_welford(self, flat: torch.Tensor) -> None:
            """Параллельное объединение выборок по алгоритму Chan/Welford в float64."""
            n_b = int(flat.shape[0])
            if n_b == 0:
                return
            f64 = flat.to(dtype=torch.float64)
            mean_b = f64.mean(dim=0)
            m2_b = ((f64 - mean_b) ** 2).sum(dim=0)

            if self._calib_count == 0 or self._calib_mean is None or self._calib_m2 is None:
                self._calib_count = n_b
                self._calib_mean = mean_b
                self._calib_m2 = m2_b
                return

            if self._calib_mean.device != f64.device:
                self._calib_mean = self._calib_mean.to(f64.device)
                self._calib_m2 = self._calib_m2.to(f64.device)

            n_a = self._calib_count
            n_total = n_a + n_b
            delta = mean_b - self._calib_mean
            self._calib_mean = self._calib_mean + delta * (n_b / n_total)
            self._calib_m2 = (
                self._calib_m2 + m2_b + (delta * delta) * (n_a * n_b / n_total)
            )
            self._calib_count = n_total

        def finish_calibration(self) -> None:
            if (
                self._calib_count > 0
                and self._calib_mean is not None
                and self._calib_m2 is not None
            ):
                var = torch.clamp(self._calib_m2 / self._calib_count, min=0.0)
                self.running_mean.copy_(self._calib_mean.to(dtype=torch.float32))
                self.running_var.copy_(var.to(dtype=torch.float32))
            self.calibrate_mode = False
            self._calib_count = 0
            self._calib_mean = None
            self._calib_m2 = None

        def forward(
            self, x: torch.Tensor, mask: torch.Tensor | None = None
        ) -> torch.Tensor:
            orig_dtype = x.dtype
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                xf = x.to(dtype=torch.float32)
                if self.calibrate_mode:
                    with torch.no_grad():
                        flat = xf[mask] if mask is not None else xf.reshape(-1, self.dim)
                        self._accumulate_welford(flat)
                    # Выход нормализуем стационарными running_mean/running_var
                    # (в послойной калибровке слои выше данного не используются).
                    mean, var = self.running_mean, self.running_var
                elif self.training and not self.frozen:
                    flat = xf[mask] if mask is not None else xf.reshape(-1, self.dim)
                    if flat.shape[0] > 0:
                        mean = flat.mean(dim=0)
                        var = ((flat - mean) ** 2).mean(dim=0)
                        with torch.no_grad():
                            self.running_mean.lerp_(mean.detach(), self.momentum)
                            self.running_var.lerp_(var.detach(), self.momentum)
                    else:
                        mean, var = self.running_mean, self.running_var
                else:
                    mean, var = self.running_mean, self.running_var

                scale = self.target_rms * torch.rsqrt(var + self.eps)
                out = (xf - mean) * scale
            return out.to(dtype=orig_dtype)

    class TdnnSpliceLinear(nn.Module):
        """Слой <TdnnComponent> (сплит по offsets + линейная/аффинная проекция)."""

        def __init__(
            self,
            in_dim: int,
            out_dim: int,
            offsets: tuple[int, ...],
            bias: bool = True,
        ):
            super().__init__()
            self.offsets = tuple(int(o) for o in offsets)
            self.linear = nn.Linear(in_dim * len(self.offsets), out_dim, bias=bias)
            nn.init.normal_(
                self.linear.weight, mean=0.0, std=1.0 / math.sqrt(self.linear.in_features)
            )
            if self.linear.bias is not None:
                nn.init.zeros_(self.linear.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if len(self.offsets) == 1 and self.offsets[0] == 0:
                spliced = x
            else:
                spliced = torch.cat(
                    [_clamp_offset_tensor(x, o) for o in self.offsets], dim=-1
                )
            return self.linear(spliced)

    class TdnnfBlock(nn.Module):
        """Факторизованный блок TDNN-F: linear -> affine -> ReLU -> BatchNorm + bypass * prev."""

        def __init__(
            self,
            width: int,
            rank: int,
            lin_offsets: tuple[int, ...],
            aff_offsets: tuple[int, ...],
            bypass_scale: float = 0.75,
        ):
            super().__init__()
            self.lin_offsets = tuple(int(o) for o in lin_offsets)
            self.aff_offsets = tuple(int(o) for o in aff_offsets)
            self.bypass_scale = float(bypass_scale)
            self.linear = TdnnSpliceLinear(width, rank, self.lin_offsets, bias=False)
            self.affine = TdnnSpliceLinear(rank, width, self.aff_offsets, bias=True)
            self.bn = FixedBatchNorm(width, eps=1e-3, target_rms=1.0)

        def forward(
            self, x: torch.Tensor, mask: torch.Tensor | None = None
        ) -> torch.Tensor:
            h = self.linear(x)
            h = self.affine(h)
            h = F.relu(h)
            h = self.bn(h, mask)
            return self.bypass_scale * x + h

    class ChainTdnnfNet(nn.Module):
        """PyTorch TDNN-F с точным 1-в-1 экспортом в дескрипторы ruasr2 (model.json + weights.npz)."""

        def __init__(
            self,
            num_pdfs: int,
            profile: str | TdnnfProfile | dict = "large",
        ):
            super().__init__()
            self.profile = resolve_profile(profile)
            self.num_pdfs = int(num_pdfs)
            self.left = self.profile.left_context
            self.right = self.profile.right_context
            self.subsampling = self.profile.subsampling

            w = self.profile.width
            r = self.profile.rank
            feat_dim = self.profile.feat_dim

            # 1. Входной BatchNorm поверх MFCC и выбранных временных разностей.
            self.input_bn = FixedBatchNorm(feat_dim, eps=1e-3, target_rms=1.0)

            # 2. Входной слой tdnn1: Affine(feat_dim -> width) -> ReLU -> BatchNorm(width)
            self.tdnn1_aff = nn.Linear(feat_dim, w, bias=True)
            nn.init.normal_(self.tdnn1_aff.weight, 0.0, 1.0 / math.sqrt(feat_dim))
            nn.init.zeros_(self.tdnn1_aff.bias)
            self.tdnn1_bn = FixedBatchNorm(w, eps=1e-3, target_rms=1.0)

            # 3. Стек факторизованных блоков tdnnf2..tdnnfN
            self.blocks = nn.ModuleList(
                [
                    TdnnfBlock(
                        width=w,
                        rank=r,
                        lin_offsets=lin_o,
                        aff_offsets=aff_o,
                        bypass_scale=self.profile.bypass_scale,
                    )
                    for lin_o, aff_o in self.profile.blocks
                ]
            )

            # 4. Предвыходная проекция prefinal (для large: 512->192->512->192)
            pdim = self.profile.prefinal_dim
            self.use_prefinal = pdim > 0
            if self.use_prefinal:
                self.prefinal_l = nn.Linear(w, pdim, bias=False)
                self.prefinal_aff = nn.Linear(pdim, w, bias=True)
                self.prefinal_bn1 = FixedBatchNorm(w, eps=1e-3, target_rms=1.0)
                self.prefinal_lin = nn.Linear(w, pdim, bias=False)
                self.prefinal_bn2 = FixedBatchNorm(pdim, eps=1e-3, target_rms=1.0)
                for lin in (self.prefinal_l, self.prefinal_aff, self.prefinal_lin):
                    nn.init.normal_(lin.weight, 0.0, 1.0 / math.sqrt(lin.in_features))
                nn.init.zeros_(self.prefinal_aff.bias)
                head_in = pdim
            else:
                head_in = w

            # 5. Две выходные головы: основная (LF-MMI) и вспомогательная (xent, не экспортируется).
            self.output_aff = nn.Linear(head_in, self.num_pdfs, bias=True)
            self.output_xent = nn.Linear(head_in, self.num_pdfs, bias=True)
            for head in (self.output_aff, self.output_xent):
                nn.init.normal_(head.weight, 0.0, 1.0 / math.sqrt(head_in))
                nn.init.zeros_(head.bias)

        def bn_modules(self) -> list[FixedBatchNorm]:
            """Возвращает все слои BatchNorm строго в топологическом порядке от входа к выходу."""
            layers: list[FixedBatchNorm] = [self.input_bn, self.tdnn1_bn]
            for blk in self.blocks:
                layers.append(blk.bn)
            if self.use_prefinal:
                layers.extend((self.prefinal_bn1, self.prefinal_bn2))
            return layers

        def set_freeze_bn(self, frozen: bool) -> None:
            for m in self.bn_modules():
                m.frozen = bool(frozen)

        def start_bn_calibration(self, layer_idx: int | None = None) -> None:
            """Включает режим калибровки для одного BN-слоя (рекомендуется) или всех сразу."""
            layers = self.bn_modules()
            for i, m in enumerate(layers):
                if layer_idx is None or i == layer_idx:
                    m.start_calibration()
                else:
                    m.calibrate_mode = False
                    m.frozen = True

        def finish_bn_calibration(self, layer_idx: int | None = None) -> None:
            layers = self.bn_modules()
            if layer_idx is None:
                for m in layers:
                    m.finish_calibration()
            else:
                layers[layer_idx].finish_calibration()

        @torch.no_grad()
        def calibrate_bn(self, batches, device=None) -> None:
            """Точная послойная калибровка всех FixedBatchNorm по чистой речи (Этап 5б).

            ``batches`` — переиспользуемая коллекция или фабрика-генератор кортежей
            ``(feats, lengths)``. Слои калибруются строго по одному от входа к выходу,
            что исключает каскадный дрейф распределений глубоких слоёв.
            """
            was_training = self.training
            self.eval()
            layers = self.bn_modules()
            for idx in range(len(layers)):
                self.start_bn_calibration(layer_idx=idx)
                iterable = batches() if callable(batches) else batches
                for feats, lengths in iterable:
                    if device is not None:
                        feats = feats.to(device)
                        if lengths is not None:
                            lengths = lengths.to(device)
                    self.forward(feats, lengths)
                self.finish_bn_calibration(layer_idx=idx)
            self.train(was_training)

        def _pad_batch_edge(
            self, feats: torch.Tensor, lengths: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Выполняет edge-паддинг (left, right) и строит маску валидных кадров речи."""
            B, T, C = feats.shape
            total_T = self.left + T + self.right
            mask = torch.zeros((B, total_T), dtype=torch.bool, device=feats.device)

            if lengths is None:
                left_pad = feats[:, :1, :].expand(B, self.left, C)
                right_pad = feats[:, -1:, :].expand(B, self.right, C)
                mask[:, self.left : self.left + T] = True
                return torch.cat((left_pad, feats, right_pad), dim=1), mask

            lengths_1d = torch.as_tensor(lengths, dtype=torch.long).reshape(-1)
            if len(lengths_1d) != B:
                raise ValueError(f"lengths size {len(lengths_1d)} != batch size {B}")

            padded = torch.empty(
                (B, total_T, C), dtype=feats.dtype, device=feats.device
            )
            for b in range(B):
                L = int(lengths_1d[b].item())
                if not (1 <= L <= T):
                    raise ValueError(f"invalid length {L} for T={T} at batch index {b}")
                padded[b, : self.left] = feats[b, 0]
                padded[b, self.left : self.left + L] = feats[b, :L]
                padded[b, self.left + L :] = feats[b, L - 1]
                mask[b, self.left : self.left + L] = True
            return padded, mask

        def forward(
            self,
            feats: torch.Tensor,
            lengths: torch.Tensor | None = None,
            return_xent: bool = False,
        ):
            """feats: (B, T, C) или (T, C) -> логиты (B, T_out, num_pdfs) [+ xent]."""
            squeeze = feats.ndim == 2
            if squeeze:
                feats = feats.unsqueeze(0)
            T = feats.shape[1]
            x, mask = self._pad_batch_edge(feats, lengths)
            h = _compute_input_deltas(x, self.profile.delta_order)
            h = self.input_bn(h, mask)

            h = self.tdnn1_aff(h)
            h = F.relu(h)
            h = self.tdnn1_bn(h, mask)

            for blk in self.blocks:
                h = blk(h, mask)

            if self.use_prefinal:
                h = self.prefinal_l(h)
                h = self.prefinal_aff(h)
                h = F.relu(h)
                h = self.prefinal_bn1(h, mask)
                h = self.prefinal_lin(h)
                h = self.prefinal_bn2(h, mask)

            # Субсэмплинг с той же фазой, что и ruasr2.runtime.Model.acoustic_scores
            h_sub = h[:, self.left : self.left + T : self.subsampling, :]
            out = self.output_aff(h_sub)
            if return_xent:
                xent = self.output_xent(h_sub)
                if squeeze:
                    return out.squeeze(0), xent.squeeze(0)
                return out, xent
            return out.squeeze(0) if squeeze else out

        def metadata(self) -> dict:
            """Формирует описание графа дескрипторов для model.json (без output_xent)."""
            nodes: dict[str, dict] = {
                "input": {"kind": "input", "dim": int(self.profile.num_ceps)}
            }
            components: dict[str, dict] = {}

            def add_comp(name: str, kind: str, desc: str, **extra) -> str:
                nodes[name] = {"kind": "component", "component": name, "desc": desc}
                components[name] = {"type": f"<{kind}Component>", **extra}
                return name

            prev = add_comp(
                "input_bn",
                "BatchNorm",
                delta_desc(self.profile.delta_order),
                epsilon=self.input_bn.eps,
                targetrms=self.input_bn.target_rms,
            )
            prev = add_comp("tdnn1_aff", "NaturalGradientAffine", prev)
            prev = add_comp("tdnn1_relu", "RectifiedLinear", prev)
            prev = add_comp(
                "tdnn1_bn",
                "BatchNorm",
                prev,
                epsilon=self.tdnn1_bn.eps,
                targetrms=self.tdnn1_bn.target_rms,
            )

            for idx, blk in enumerate(self.blocks, start=2):
                prefix = f"tdnnf{idx}"
                lin = add_comp(
                    f"{prefix}_l", "Tdnn", prev, offsets=list(blk.lin_offsets)
                )
                aff = add_comp(
                    f"{prefix}_a", "Tdnn", lin, offsets=list(blk.aff_offsets)
                )
                relu = add_comp(f"{prefix}_relu", "RectifiedLinear", aff)
                bn = add_comp(
                    f"{prefix}_bn",
                    "BatchNorm",
                    relu,
                    epsilon=blk.bn.eps,
                    targetrms=blk.bn.target_rms,
                )
                prev = add_comp(
                    f"{prefix}_noop",
                    "NoOp",
                    f"Sum(Scale({blk.bypass_scale}, {prev}), {bn})",
                )

            if self.use_prefinal:
                prev = add_comp("prefinal_l", "Linear", prev)
                prev = add_comp("prefinal_aff", "NaturalGradientAffine", prev)
                prev = add_comp("prefinal_relu", "RectifiedLinear", prev)
                prev = add_comp(
                    "prefinal_bn1",
                    "BatchNorm",
                    prev,
                    epsilon=self.prefinal_bn1.eps,
                    targetrms=self.prefinal_bn1.target_rms,
                )
                prev = add_comp("prefinal_lin", "Linear", prev)
                prev = add_comp(
                    "prefinal_bn2",
                    "BatchNorm",
                    prev,
                    epsilon=self.prefinal_bn2.eps,
                    targetrms=self.prefinal_bn2.target_rms,
                )

            head = add_comp("output_aff", "NaturalGradientAffine", prev)
            nodes["output"] = {"kind": "output", "desc": head}

            return {
                "nodes": nodes,
                "components": components,
                "left": self.left,
                "right": self.right,
                "network": self.profile.to_dict(),
            }

        def export_weights(self) -> dict[str, np.ndarray]:
            """Возвращает словарь float32-массивов для weights.npz (отбрасывая output_xent)."""

            def npf(t: torch.Tensor) -> np.ndarray:
                return t.detach().cpu().numpy().astype(np.float32, copy=True)

            weights: dict[str, np.ndarray] = {
                "input_bn/mean": npf(self.input_bn.running_mean),
                "input_bn/var": npf(self.input_bn.running_var),
                "tdnn1_aff/W": npf(self.tdnn1_aff.weight),
                "tdnn1_aff/b": npf(self.tdnn1_aff.bias),
                "tdnn1_bn/mean": npf(self.tdnn1_bn.running_mean),
                "tdnn1_bn/var": npf(self.tdnn1_bn.running_var),
            }
            for idx, blk in enumerate(self.blocks, start=2):
                prefix = f"tdnnf{idx}"
                weights[f"{prefix}_l/W"] = npf(blk.linear.linear.weight)
                weights[f"{prefix}_a/W"] = npf(blk.affine.linear.weight)
                weights[f"{prefix}_a/b"] = npf(blk.affine.linear.bias)
                weights[f"{prefix}_bn/mean"] = npf(blk.bn.running_mean)
                weights[f"{prefix}_bn/var"] = npf(blk.bn.running_var)

            if self.use_prefinal:
                weights["prefinal_l/W"] = npf(self.prefinal_l.weight)
                weights["prefinal_aff/W"] = npf(self.prefinal_aff.weight)
                weights["prefinal_aff/b"] = npf(self.prefinal_aff.bias)
                weights["prefinal_bn1/mean"] = npf(self.prefinal_bn1.running_mean)
                weights["prefinal_bn1/var"] = npf(self.prefinal_bn1.running_var)
                weights["prefinal_lin/W"] = npf(self.prefinal_lin.weight)
                weights["prefinal_bn2/mean"] = npf(self.prefinal_bn2.running_mean)
                weights["prefinal_bn2/var"] = npf(self.prefinal_bn2.running_var)

            weights["output_aff/W"] = npf(self.output_aff.weight)
            weights["output_aff/b"] = npf(self.output_aff.bias)
            return weights

        def export_param_count(self) -> int:
            """Число обучаемых параметров, попадающих в боевой экспорт (без output_xent и BN stats)."""
            total = 0
            for k, v in self.export_weights().items():
                if k.endswith("/W") or k.endswith("/b"):
                    total += int(v.size)
            return total

    def export_to_ruasr2(
        model: ChainTdnnfNet,
        out_dir: str | Path,
        decoder: dict | None = None,
    ) -> tuple[Path, Path]:
        """Атомарно экспортирует граф model.json и веса weights.npz (без output_xent)."""
        _require_torch()
        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        dec = decoder or {}
        cfg = {
            "frame-subsampling-factor": str(model.subsampling),
            "endpoint.silence-phones": "1",
            "endpoint.rule3.min-trailing-silence": str(
                dec.get("min_trailing_silence", "1")
            ),
            "acoustic-scale": "1",
            "beam": str(dec.get("beam", "10")),
            "min-active": "0",
            "max-active": str(dec.get("max_active", "3000")),
        }
        meta = dict(start=0, config=cfg, **model.metadata())
        model_json = dst / "model.json"
        meta_tmp = dst / "model.json.tmp"
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf8")
        os.replace(meta_tmp, model_json)

        weights_npz = dst / "weights.npz"
        w_tmp = dst / "weights.npz.tmp"
        with w_tmp.open("wb") as f:
            np.savez(f, **model.export_weights())
        os.replace(w_tmp, weights_npz)
        return model_json, weights_npz

else:

    class TorchPoveyMFCC:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    class ChainTdnnfNet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            _require_torch()

    def export_to_ruasr2(*args, **kwargs):  # type: ignore[misc]
        _require_torch()
