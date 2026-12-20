"""Сборщик аудиокорпуса (Этап 1) в FLAC 16 кГц mono с фильтрами качества и RIRS_NOISES.

Пример запуска:
    python -m training.build_audio_corpus --preset 250h --out-dir D:\\asr_data\\corpus_250h --download-noises --resume
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ruasr2.evaluate import corpus as read_kaldi_corpus
from ruasr2.g2p import g2p_word, is_russian_word, normalize_text

TARGET_SR = 16000
MIN_DURATION_SEC = 0.6
MAX_DURATION_SEC = 20.0
MIN_CHARS_PER_SEC = 3.0
MAX_CHARS_PER_SEC = 25.0
MIN_RMS_DBFS = -50.0
MAX_CLIP_RATIO = 0.05
CLIP_THRESHOLD = 0.998

SLR28_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"

_FORBIDDEN_CHARS = re.compile(r"[0-9A-Za-z]")
_TEXT_CANDIDATE_KEYS = ("transcription", "text", "sentence", "normalized_text", "utterance")

# Источники HF (Parquet-совместимые с datasets>=5) и бюджеты часов по пресетам.
SOURCES = [
    {
        "name": "sova_rudevices",
        "hf_id": "bond005/sova_rudevices",
        "hf_config": None,
        "train_splits": ("train",),
        "dev_splits": ("validation", "test", "dev"),
        "dev_bucket": "dev_sova",
    },
    {
        "name": "rulibrispeech",
        "hf_id": "bond005/rulibrispeech",
        "hf_config": None,
        "train_splits": ("train",),
        "dev_splits": ("validation", "dev", "test"),
        "dev_bucket": "dev_ruls",
    },
    {
        "name": "golos_crowd",
        "hf_id": "bond005/sberdevices_golos_10h_crowd",
        "hf_config": None,
        "train_splits": ("train",),
        "dev_splits": ("test", "validation"),
        "dev_bucket": "dev_golos",
    },
    {
        "name": "golos_farfield",
        "hf_id": "bond005/sberdevices_golos_100h_farfield",
        "hf_config": None,
        "train_splits": ("train",),
        "dev_splits": ("test", "validation"),
        "dev_bucket": "dev_golos",
    },
    {
        "name": "taiga_speech",
        "hf_id": "bond005/taiga_speech",
        "hf_config": None,
        "train_splits": ("train",),
        "dev_splits": (),
        "dev_bucket": "dev_taiga",
    },
]

PRESETS: dict[str, dict[str, tuple[float, float]]] = {
    # source_name: (train_hours, dev_hours)
    "smoke": {
        "sova_rudevices": (0.05, 0.02),
        "rulibrispeech": (0.05, 0.02),
        "golos_crowd": (0.04, 0.015),
        "golos_farfield": (0.03, 0.01),
        "taiga_speech": (0.03, 0.0),
    },
    "60h": {
        "sova_rudevices": (22.0, 0.5),
        "rulibrispeech": (20.0, 0.5),
        "golos_crowd": (8.0, 0.25),
        "golos_farfield": (6.0, 0.25),
        "taiga_speech": (4.0, 0.0),
    },
    "120h": {
        "sova_rudevices": (45.0, 0.6),
        "rulibrispeech": (40.0, 0.6),
        "golos_crowd": (10.0, 0.35),
        "golos_farfield": (10.0, 0.35),
        "taiga_speech": (15.0, 0.0),
    },
    "250h": {
        "sova_rudevices": (90.0, 0.75),
        "rulibrispeech": (95.0, 0.75),
        "golos_crowd": (10.0, 0.4),
        "golos_farfield": (11.0, 0.35),
        "taiga_speech": (55.0, 0.0),
    },
}


def to_pcm16_mono_16k(samples: np.ndarray, sr: int) -> np.ndarray:
    """Приводит аудио к моно 16 кГц int16 с полифазным ресемплингом."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    elif x.ndim != 1:
        raise ValueError(f"unsupported audio ndim={x.ndim}")
    if sr <= 0:
        raise ValueError(f"invalid sample rate {sr}")
    if sr != TARGET_SR:
        g = math.gcd(TARGET_SR, sr)
        x = resample_poly(x, TARGET_SR // g, sr // g).astype(np.float32, copy=False)
    return np.clip(np.rint(x * 32768.0), -32768, 32767).astype("<i2")


def clean_russian_text(raw_text: str) -> str | None:
    """Фильтр текста: только кириллица в нижнем регистре, без цифр и латиницы."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    if _FORBIDDEN_CHARS.search(raw_text):
        return None
    tokens = normalize_text(raw_text)
    if not tokens:
        return None
    if not all(is_russian_word(tok) and bool(g2p_word(tok)) for tok in tokens):
        return None
    return " ".join(tokens)


def filter_utterance(
    pcm16: np.ndarray, raw_text: str
) -> tuple[bool, str, dict]:
    """Применяет 5 оффлайн-фильтров качества (6-й — align_clean в Этапе 3).

    Возвращает ``(passed, reason, info)``.
    """
    norm_text = clean_russian_text(raw_text)
    if norm_text is None:
        return False, "invalid_text", {}

    n_samples = int(len(pcm16))
    duration = n_samples / TARGET_SR
    if not (MIN_DURATION_SEC <= duration <= MAX_DURATION_SEC):
        return False, "duration", {"duration": duration}

    chars_per_sec = len(norm_text) / duration
    if not (MIN_CHARS_PER_SEC <= chars_per_sec <= MAX_CHARS_PER_SEC):
        return False, "speech_rate", {"chars_per_sec": chars_per_sec}

    x = pcm16.astype(np.float64) / 32768.0
    rms = float(np.sqrt(np.mean(x * x)))
    rms_db = 20.0 * math.log10(max(rms, 1e-12))
    if rms_db < MIN_RMS_DBFS:
        return False, "low_rms", {"rms_db": rms_db}

    clip_ratio = float(np.mean(np.abs(x) >= CLIP_THRESHOLD))
    if clip_ratio >= MAX_CLIP_RATIO:
        return False, "clipping", {"clip_ratio": clip_ratio}

    sha256 = hashlib.sha256(pcm16.astype("<i2", copy=False).tobytes()).hexdigest()
    return (
        True,
        "ok",
        {
            "text": norm_text,
            "duration": round(duration, 4),
            "rms_db": round(rms_db, 2),
            "clip_ratio": round(clip_ratio, 5),
            "sha256": sha256,
        },
    )


def write_flac_atomic(path: Path, pcm16: np.ndarray) -> None:
    """Атомарно записывает PCM16 16 кГц mono в сжатый без потерь FLAC."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    sf.write(tmp, pcm16, TARGET_SR, format="FLAC", subtype="PCM_16")
    os.replace(tmp, path)


def _decode_hf_audio(audio_obj: dict) -> tuple[np.ndarray, int]:
    """Декодирует аудио из HF streaming при Audio(decode=False) через soundfile."""
    if not isinstance(audio_obj, dict):
        raise ValueError("expected audio dict from Audio(decode=False)")
    raw_bytes = audio_obj.get("bytes")
    if raw_bytes:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        return data, int(sr)
    path = audio_obj.get("path")
    if path:
        data, sr = sf.read(path, dtype="float32", always_2d=False)
        return data, int(sr)
    raise ValueError("HF audio entry has neither bytes nor path")


def _extract_text(row: dict) -> str:
    for key in _TEXT_CANDIDATE_KEYS:
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _load_existing_manifest(out_dir: Path) -> list[dict]:
    manifest_path = out_dir / "manifest.jsonl"
    if not manifest_path.exists():
        return []
    records: list[dict] = []
    with manifest_path.open(encoding="utf8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                # Обрезанная последняя строка после аварийной остановки.
                continue
            rel = rec.get("rel_path")
            if rel and (out_dir / rel).exists():
                records.append(rec)
    return records


def _write_kaldi_dir(split_dir: Path, out_dir: Path, records: list[dict]) -> None:
    split_dir.mkdir(parents=True, exist_ok=True)
    sorted_recs = sorted(records, key=lambda r: r["utt_id"])
    wav_tmp = split_dir / "wav.scp.tmp"
    txt_tmp = split_dir / "text.tmp"
    with (
        wav_tmp.open("w", encoding="utf8", newline="\n") as fw,
        txt_tmp.open("w", encoding="utf8", newline="\n") as ft,
    ):
        for r in sorted_recs:
            abs_audio = (out_dir / r["rel_path"]).resolve()
            try:
                rel_from_split = os.path.relpath(abs_audio, split_dir.resolve())
            except ValueError:
                rel_from_split = str(abs_audio)
            rel_from_split = rel_from_split.replace("\\", "/")
            fw.write(f"{r['utt_id']} {rel_from_split}\n")
            ft.write(f"{r['utt_id']} {r['text']}\n")
    os.replace(wav_tmp, split_dir / "wav.scp")
    os.replace(txt_tmp, split_dir / "text")


def export_kaldi_splits(
    out_dir: Path, records: list[dict], rejects: dict | None = None
) -> dict:
    """Генерирует Kaldi-каталоги train/, dev_sova/, dev_ruls/, dev_golos/, dev_all/."""
    by_split: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_split[rec["split"]].append(rec)

    dev_all: list[dict] = []
    for dev_name in ("dev_sova", "dev_ruls", "dev_golos"):
        if by_split[dev_name]:
            _write_kaldi_dir(out_dir / dev_name, out_dir, by_split[dev_name])
            dev_all.extend(by_split[dev_name])
    if dev_all:
        _write_kaldi_dir(out_dir / "dev_all", out_dir, dev_all)
    if by_split["train"]:
        _write_kaldi_dir(out_dir / "train", out_dir, by_split["train"])

    summary = {
        "total_utterances": len(records),
        "total_hours": round(sum(r["duration"] for r in records) / 3600.0, 4),
        "splits": {
            split: {
                "utterances": len(items),
                "hours": round(sum(r["duration"] for r in items) / 3600.0, 4),
            }
            for split, items in sorted(by_split.items())
        },
    }
    if rejects is not None:
        summary["rejects"] = dict(rejects)
    tmp_sum = out_dir / "corpus_summary.json.tmp"
    tmp_sum.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    os.replace(tmp_sum, out_dir / "corpus_summary.json")
    return summary


def index_rirs_noises(noise_root: Path) -> tuple[int, int]:
    """Индексирует распакованные RIR и шумы SLR28 в rir_list.txt и noise_list.txt."""
    rirs: list[str] = []
    noises: list[str] = []
    for wav in sorted(noise_root.rglob("*.wav")):
        rel = wav.relative_to(noise_root).as_posix()
        lower = rel.lower()
        if "pointsource_noises" in lower or "isotropic_noises" in lower:
            noises.append(rel)
        elif "rir" in lower:
            rirs.append(rel)
        else:
            noises.append(rel)
    (noise_root / "rir_list.txt").write_text(
        "\n".join(rirs) + ("\n" if rirs else ""), encoding="utf8"
    )
    (noise_root / "noise_list.txt").write_text(
        "\n".join(noises) + ("\n" if noises else ""), encoding="utf8"
    )
    return len(rirs), len(noises)


def _safe_extract_zip(zip_path: Path, target_dir: Path) -> None:
    root = target_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            dest = (target_dir / member.filename).resolve()
            if not dest.is_relative_to(root):
                raise ValueError(f"unsafe zip member path: {member.filename}")
        zf.extractall(target_dir)


def download_rirs_noises(
    out_dir: Path, resume: bool = True, keep_archive: bool = False
) -> Path:
    """Скачивает и безопасно распаковывает OpenSLR SLR28 (RIRS_NOISES)."""
    noise_root = out_dir / "augment_rirs_noises"
    rir_list = noise_root / "rir_list.txt"
    noise_list = noise_root / "noise_list.txt"
    if resume and rir_list.exists() and noise_list.exists():
        if rir_list.read_text(encoding="utf8").strip():
            print(f"[SLR28] Использую существующий каталог {noise_root}")
            return noise_root

    noise_root.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "rirs_noises.zip"
    part = out_dir / "rirs_noises.zip.part"

    if not archive.exists():
        print(f"[SLR28] Скачивание {SLR28_URL} -> {archive}")
        existing = part.stat().st_size if (resume and part.exists()) else 0
        if existing > 0 and zipfile.is_zipfile(part):
            os.replace(part, archive)
        else:
            req = urllib.request.Request(SLR28_URL)
            if existing > 0:
                req.add_header("Range", f"bytes={existing}-")
            try:
                resp = urllib.request.urlopen(req, timeout=60)
            except urllib.error.HTTPError as err:
                if err.code == 416:
                    existing = 0
                    resp = urllib.request.urlopen(
                        urllib.request.Request(SLR28_URL), timeout=60
                    )
                else:
                    raise
            with resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if (existing > 0 and status == 206) else "wb"
                with part.open(mode) as dst:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        dst.write(chunk)
            os.replace(part, archive)

    print(f"[SLR28] Распаковка {archive} -> {noise_root}")
    _safe_extract_zip(archive, noise_root)
    n_rirs, n_noises = index_rirs_noises(noise_root)
    print(f"[SLR28] Готово: {n_rirs} RIR, {n_noises} шумов")
    if not keep_archive and archive.exists():
        archive.unlink()
    return noise_root


class CorpusBuilder:
    """Управляет инкрементальной сборкой корпуса с гарантией нулевой утечки dev -> train."""

    def __init__(self, out_dir: Path, resume: bool = False):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.out_dir / "manifest.jsonl"
        self.records: list[dict] = []
        self.seen_hashes: set[str] = set()
        self.seen_utt_ids: set[str] = set()
        self.dev_hashes: set[str] = set()
        self.dev_texts: set[str] = set()
        self.train_texts: set[str] = set()
        self.seconds_by_bucket: dict[tuple[str, str], float] = defaultdict(float)
        self.counters: dict[tuple[str, str], int] = defaultdict(int)
        self.rejects: Counter = Counter()

        if resume:
            self.records = _load_existing_manifest(self.out_dir)
            for rec in self.records:
                self.seen_hashes.add(rec["sha256"])
                self.seen_utt_ids.add(rec["utt_id"])
                if rec["split"].startswith("dev"):
                    self.dev_hashes.add(rec["sha256"])
                    self.dev_texts.add(rec["text"])
                else:
                    self.train_texts.add(rec["text"])
                key = (rec["split"], rec["source"])
                self.seconds_by_bucket[key] += float(rec["duration"])
                self.counters[key] += 1
            # Перезаписываем manifest.jsonl чисто (убирая возможную битую последнюю строку).
            self._rewrite_manifest()
        elif self.manifest_path.exists():
            self.manifest_path.unlink()

    def _rewrite_manifest(self) -> None:
        tmp = self.manifest_path.with_name("manifest.jsonl.tmp")
        with tmp.open("w", encoding="utf8", newline="\n") as f:
            for rec in self.records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(tmp, self.manifest_path)

    def try_add(
        self,
        split: str,
        source: str,
        pcm16: np.ndarray,
        raw_text: str,
        manifest_fp,
        utt_prefix: str | None = None,
    ) -> bool:
        passed, reason, info = filter_utterance(pcm16, raw_text)
        if not passed:
            self.rejects[reason] += 1
            return False

        sha = info["sha256"]
        text = info["text"]
        if sha in self.seen_hashes:
            self.rejects["duplicate_audio"] += 1
            return False
        if split.startswith("dev"):
            if text in self.train_texts:
                self.rejects["train_dev_leak_blocked"] += 1
                return False
        else:
            if sha in self.dev_hashes or text in self.dev_texts:
                self.rejects["dev_leak_blocked"] += 1
                return False

        key = (split, source)
        self.counters[key] += 1
        prefix = utt_prefix or f"{split}_{source}"
        utt_id = f"{prefix}_{self.counters[key]:07d}"
        while utt_id in self.seen_utt_ids:
            self.counters[key] += 1
            utt_id = f"{prefix}_{self.counters[key]:07d}"

        rel_path = f"audio/{split}/{source}/{utt_id}.flac"
        write_flac_atomic(self.out_dir / rel_path, pcm16)

        rec = {
            "utt_id": utt_id,
            "split": split,
            "source": source,
            "rel_path": rel_path,
            "text": text,
            "duration": info["duration"],
            "rms_db": info["rms_db"],
            "clip_ratio": info["clip_ratio"],
            "sha256": sha,
        }
        manifest_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest_fp.flush()

        self.records.append(rec)
        self.seen_hashes.add(sha)
        self.seen_utt_ids.add(utt_id)
        if split.startswith("dev"):
            self.dev_hashes.add(sha)
            self.dev_texts.add(text)
        else:
            self.train_texts.add(text)
        self.seconds_by_bucket[key] += info["duration"]
        return True

    def ingest_local_kaldi_dir(
        self, folder: Path, split: str, source: str, manifest_fp, max_hours: float | None = None
    ) -> int:
        target_sec = max_hours * 3600.0 if max_hours is not None else float("inf")
        added = 0
        for _, ref, wav_path in read_kaldi_corpus(folder):
            if self.seconds_by_bucket[(split, source)] >= target_sec:
                break
            try:
                data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
                pcm16 = to_pcm16_mono_16k(data, int(sr))
            except Exception:
                self.rejects["decode_error"] += 1
                continue
            if self.try_add(split, source, pcm16, ref, manifest_fp):
                added += 1
        return added

    def ingest_hf_source(
        self,
        src: dict,
        split_kind: str,
        target_hours: float,
        manifest_fp,
        hf_token: str | None = None,
    ) -> int:
        from datasets import Audio, load_dataset

        bucket_split = src["dev_bucket"] if split_kind == "dev" else "train"
        target_sec = target_hours * 3600.0
        key = (bucket_split, src["name"])
        if self.seconds_by_bucket[key] >= target_sec:
            print(
                f"[{src['name']}/{bucket_split}] Уже набрано "
                f"{self.seconds_by_bucket[key] / 3600.0:.2f} ч >= {target_hours:.2f} ч, пропуск."
            )
            return 0

        candidate_splits = (
            src["dev_splits"] if split_kind == "dev" else src["train_splits"]
        )
        ds = None
        last_err = None
        for hf_split in candidate_splits:
            try:
                kwargs = {"split": hf_split, "streaming": True}
                if hf_token:
                    kwargs["token"] = hf_token
                if src["hf_config"]:
                    ds = load_dataset(src["hf_id"], src["hf_config"], **kwargs)
                else:
                    ds = load_dataset(src["hf_id"], **kwargs)
                break
            except Exception as exc:  # pragma: no cover - сетевой fallback
                last_err = exc
        if ds is None:
            print(
                f"[WARN] Не удалось открыть {src['hf_id']} ({src['hf_config']}) "
                f"сплиты {candidate_splits}: {last_err}",
                file=sys.stderr,
            )
            return 0

        try:
            ds = ds.cast_column("audio", Audio(decode=False))
        except Exception:
            pass

        added = 0
        print(
            f"[{src['name']}/{bucket_split}] Цель: {target_hours:.2f} ч "
            f"(уже {self.seconds_by_bucket[key] / 3600.0:.2f} ч)",
            flush=True,
        )
        for row in ds:
            if self.seconds_by_bucket[key] >= target_sec:
                break
            try:
                audio_raw, sr = _decode_hf_audio(row["audio"])
                pcm16 = to_pcm16_mono_16k(audio_raw, sr)
                raw_text = _extract_text(row)
            except Exception:
                self.rejects["decode_error"] += 1
                continue
            if self.try_add(bucket_split, src["name"], pcm16, raw_text, manifest_fp):
                added += 1
                if added % 500 == 0:
                    print(
                        f"  [{src['name']}/{bucket_split}] +{added} записей, "
                        f"всего {self.seconds_by_bucket[key] / 3600.0:.2f}/{target_hours:.2f} ч",
                        flush=True,
                    )
        print(
            f"[{src['name']}/{bucket_split}] Завершено: +{added} записей, "
            f"итого {self.seconds_by_bucket[key] / 3600.0:.2f} ч",
            flush=True,
        )
        return added


def build_corpus(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out_dir)
    builder = CorpusBuilder(out_dir, resume=args.resume)
    preset = PRESETS[args.preset]

    with builder.manifest_path.open("a", encoding="utf8", newline="\n") as mfp:
        # 1. Сначала ВСЕ dev-сплиты, чтобы гарантировать 0 утечек dev -> train.
        if not args.skip_hf:
            for src in SOURCES:
                _, dev_h = preset[src["name"]]
                if dev_h > 0:
                    builder.ingest_hf_source(
                        src, "dev", dev_h, mfp, hf_token=args.hf_token
                    )

        # 2. Затем локальные Kaldi-каталоги (если указаны) — в train.
        for idx, local_dir in enumerate(args.local_kaldi_dirs or ()):
            p = Path(local_dir)
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", p.name).strip("_") or "dir"
            builder.ingest_local_kaldi_dir(
                p, "train", f"local_{idx}_{safe_name}", mfp
            )

        # 3. Затем HF train-сплиты.
        if not args.skip_hf:
            for src in SOURCES:
                train_h, _ = preset[src["name"]]
                if train_h > 0:
                    builder.ingest_hf_source(
                        src, "train", train_h, mfp, hf_token=args.hf_token
                    )

    if args.download_noises:
        download_rirs_noises(
            out_dir, resume=args.resume, keep_archive=args.keep_archives
        )

    summary = export_kaldi_splits(out_dir, builder.records, rejects=builder.rejects)
    print("Готово:", json.dumps(summary, ensure_ascii=False))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Сборщик русского аудиокорпуса FLAC 16 кГц с фильтрами качества"
    )
    p.add_argument(
        "--preset",
        choices=tuple(PRESETS.keys()),
        default="250h",
        help="Бюджет часов по источникам (по умолчанию 250h)",
    )
    p.add_argument("--out-dir", required=True, help="Выходной каталог корпуса")
    p.add_argument(
        "--local-kaldi-dirs",
        nargs="*",
        default=[],
        help="Дополнительные локальные Kaldi-каталоги (wav.scp + text) для добавления в train",
    )
    p.add_argument(
        "--download-noises",
        action="store_true",
        help="Скачать и проиндексировать OpenSLR SLR28 (RIRS_NOISES)",
    )
    p.add_argument(
        "--keep-archives",
        action="store_true",
        help="Не удалять rirs_noises.zip после распаковки",
    )
    p.add_argument(
        "--skip-hf",
        action="store_true",
        help="Пропустить загрузку с Hugging Face (только --local-kaldi-dirs / --download-noises)",
    )
    p.add_argument(
        "--hf-token",
        default=os.environ.get("HF_TOKEN"),
        help="Опциональный токен Hugging Face (обычно не требуется)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Продолжить с последнего сохранённого файла в manifest.jsonl",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    build_corpus(parse_args(argv))


if __name__ == "__main__":
    main()
