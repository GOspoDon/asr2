"""Пакет скрининга гиперпараметров TDNN-F для Windows+RTX.

Команды:
  python -m training.hparam_study slice
  python -m training.hparam_study write-configs
  python -m training.hparam_study run --iteration 1
  python -m training.hparam_study run --iteration 2
  python -m training.hparam_study eval
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from ruasr2.evaluate import edits, table
from ruasr2.frontend import frontend_id
from training.torch_tdnnf import make_tdnnf_blocks

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "hparam"
DEFAULT_SRC = REPO_ROOT / "data" / "corpus_250h"
DEFAULT_OUT = REPO_ROOT / "data" / "corpus_hparam_5h"
DEFAULT_LM = REPO_ROOT / "data" / "lm_ru_75k"
RUNS_ROOT = REPO_ROOT / "runs" / "hparam"
MODELS_ROOT = REPO_ROOT / "models" / "hparam"
LOG_DIR = RUNS_ROOT / "logs"

TRAIN_HOURS = 5.0
DEV_MINUTES = 30.0
SEED = 42

BASE_BLOCKS = [ [list(a), list(b)] for a, b in make_tdnnf_blocks(10, "large") ]


def _blocks(num_blocks: int, scheme: str) -> list:
    return [[list(a), list(b)] for a, b in make_tdnnf_blocks(num_blocks, scheme)]


def _base_model(**overrides) -> dict:
    model = {
        "profile": "large",
        "width": 256,
        "rank": 64,
        "bypass_scale": 0.75,
        "prefinal_dim": 96,
        "num_blocks": 10,
        "stride_scheme": "large",
        "blocks": BASE_BLOCKS,
        "num_ceps": 40,
        "delta_order": 2,
    }
    model.update(overrides)
    if "blocks" not in overrides and (
        "num_blocks" in overrides or "stride_scheme" in overrides
    ):
        model["blocks"] = _blocks(
            int(model["num_blocks"]), str(model["stride_scheme"])
        )
    return model


ITER1 = [
    {"id": "base", "factor": "base", "value": "256/64/10/large/40-120", "model": _base_model()},
    {"id": "rank32", "factor": "rank", "value": "32", "model": _base_model(rank=32)},
    {"id": "rank48", "factor": "rank", "value": "48", "model": _base_model(rank=48)},
    {"id": "rank96", "factor": "rank", "value": "96", "model": _base_model(rank=96)},
    {
        "id": "stride_narrow",
        "factor": "strides",
        "value": "narrow",
        "model": _base_model(stride_scheme="narrow", blocks=_blocks(10, "narrow")),
    },
    {
        "id": "stride_wide",
        "factor": "strides",
        "value": "wide",
        "model": _base_model(stride_scheme="wide", blocks=_blocks(10, "wide")),
    },
    {
        "id": "stride_causal",
        "factor": "strides",
        "value": "causal",
        "model": _base_model(stride_scheme="causal", blocks=_blocks(10, "causal")),
    },
    {
        "id": "layers6",
        "factor": "layers",
        "value": "6",
        "model": _base_model(num_blocks=6, blocks=_blocks(6, "large")),
    },
    {
        "id": "layers8",
        "factor": "layers",
        "value": "8",
        "model": _base_model(num_blocks=8, blocks=_blocks(8, "large")),
    },
    {
        "id": "layers12",
        "factor": "layers",
        "value": "12",
        "model": _base_model(num_blocks=12, blocks=_blocks(12, "large")),
    },
]

ITER2 = [
    {
        "id": "feat_13_39",
        "factor": "frontend",
        "value": "13/39",
        "frontend": {"num_ceps": 13, "delta_order": 2},
        "model": _base_model(num_ceps=13, delta_order=2),
    },
    {
        "id": "feat_26_78",
        "factor": "frontend",
        "value": "26/78",
        "frontend": {"num_ceps": 26, "delta_order": 2},
        "model": _base_model(num_ceps=26, delta_order=2),
    },
    {
        "id": "feat_40_80",
        "factor": "frontend",
        "value": "40/80",
        "frontend": {"num_ceps": 40, "delta_order": 1},
        "model": _base_model(num_ceps=40, delta_order=1),
    },
    {
        "id": "feat_40_40",
        "factor": "frontend",
        "value": "40/40",
        "frontend": {"num_ceps": 40, "delta_order": 0},
        "model": _base_model(num_ceps=40, delta_order=0),
    },
]


def _duration_sec(path: Path) -> float:
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        return 4.0


def _read_split(folder: Path) -> list[tuple[str, str, Path, float]]:
    wavs, texts = table(folder / "wav.scp"), table(folder / "text")
    if wavs.keys() != texts.keys():
        raise ValueError(f"wav.scp/text IDs differ in {folder}")
    rows = []
    for key, rel in wavs.items():
        path = Path(rel)
        if not path.is_absolute():
            path = (folder / path).resolve()
        rows.append((key, texts[key], path, _duration_sec(path)))
    return rows


def _write_split(folder: Path, rows: list[tuple[str, str, Path, float]]) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    wav_lines = []
    text_lines = []
    hours = 0.0
    for key, text, path, dur in rows:
        wav_lines.append(f"{key} {path}")
        text_lines.append(f"{key} {text}")
        hours += dur / 3600.0
    (folder / "wav.scp").write_text("\n".join(wav_lines) + "\n", encoding="utf8")
    (folder / "text").write_text("\n".join(text_lines) + "\n", encoding="utf8")
    return {"utterances": len(rows), "hours": round(hours, 4)}


def _source_key(utt_id: str) -> str:
    stem, _, tail = str(utt_id).rpartition("_")
    if tail.isdigit() and stem:
        for prefix in ("train_", "dev_"):
            if stem.startswith(prefix):
                return stem[len(prefix) :]
        return stem
    return "unknown"


def _take_hours(rows, target_hours: float, seed: int):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    chosen = []
    acc = 0.0
    target = target_hours * 3600.0
    for idx in order:
        item = rows[int(idx)]
        chosen.append(item)
        acc += item[3]
        if acc >= target:
            break
    if not chosen:
        raise ValueError("empty slice")
    return chosen


def _take_hours_by_source(rows, target_hours: float, seed: int):
    groups: dict[str, list] = defaultdict(list)
    for row in rows:
        groups[_source_key(row[0])].append(row)
    total_sec = sum(row[3] for row in rows)
    if total_sec <= 0:
        raise ValueError("empty slice")
    chosen = []
    chosen_ids = set()
    for i, source in enumerate(sorted(groups)):
        src_rows = groups[source]
        src_sec = sum(row[3] for row in src_rows)
        share_hours = target_hours * (src_sec / total_sec)
        if share_hours <= 0:
            continue
        part = _take_hours(src_rows, share_hours, seed + i + 1)
        chosen.extend(part)
        chosen_ids.update(row[0] for row in part)
    acc = sum(row[3] for row in chosen)
    target = target_hours * 3600.0
    if acc < target:
        leftover = [row for row in rows if row[0] not in chosen_ids]
        if leftover:
            extra = _take_hours(leftover, (target - acc) / 3600.0, seed + 97)
            chosen.extend(extra)
    if not chosen:
        raise ValueError("empty slice")
    return chosen


def _source_hours(rows) -> dict[str, float]:
    hours: dict[str, float] = defaultdict(float)
    for row in rows:
        hours[_source_key(row[0])] += row[3] / 3600.0
    return {name: round(value, 4) for name, value in sorted(hours.items())}


def slice_corpus(
    src: Path = DEFAULT_SRC,
    dst: Path = DEFAULT_OUT,
    train_hours: float = TRAIN_HOURS,
    dev_minutes: float = DEV_MINUTES,
    seed: int = SEED,
) -> dict:
    src, dst = Path(src), Path(dst)
    train_dir = src / "train"
    if not (train_dir / "wav.scp").is_file():
        raise FileNotFoundError(f"не найден train корпус: {train_dir}")
    train_rows = _read_split(train_dir)
    train_ids = {r[0] for r in train_rows}
    train_texts = {r[1] for r in train_rows}

    dev_src = src / "dev_all" if (src / "dev_all" / "wav.scp").is_file() else None
    if dev_src is None:
        parts = []
        for name in ("dev_sova", "dev_ruls", "dev_golos"):
            folder = src / name
            if (folder / "wav.scp").is_file():
                parts.extend(_read_split(folder))
        if not parts:
            raise FileNotFoundError(f"не найдены dev_* в {src}")
        dev_rows = parts
    else:
        dev_rows = _read_split(dev_src)

    clean_dev = [
        row for row in dev_rows if row[0] not in train_ids and row[1] not in train_texts
    ]
    if not clean_dev:
        raise ValueError("после фильтра утечек dev пуст")

    sliced_train = _take_hours_by_source(train_rows, train_hours, seed)
    sliced_dev = _take_hours_by_source(clean_dev, dev_minutes / 60.0, seed + 1)
    summary = {
        "source": str(src),
        "train": {
            **_write_split(dst / "train", sliced_train),
            "sources": _source_hours(sliced_train),
        },
        "dev": {
            **_write_split(dst / "dev", sliced_dev),
            "sources": _source_hours(sliced_dev),
        },
        "seed": seed,
        "train_hours_target": train_hours,
        "dev_minutes_target": dev_minutes,
    }
    rirs = src / "augment_rirs_noises"
    if rirs.is_dir():
        summary["rirs_noises_dir"] = str(rirs)
    (dst / "slice_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def _rel_from_config(path: Path) -> str:
    return os.path.relpath(path, CONFIG_DIR).replace("\\", "/")


def _train_template(run_dir: Path, frontend: dict, model: dict) -> dict:
    train_dir = DEFAULT_OUT / "train"
    lexicon = DEFAULT_LM / "lexicon_variants.txt"
    rirs = DEFAULT_SRC / "augment_rirs_noises"
    return {
        "run_dir": _rel_from_config(run_dir),
        "device": "auto",
        "seed": SEED,
        "max_variants": 2,
        "phone_lm_smoothing": 1.0,
        "frontend": frontend,
        "data": {
            "train_dir": _rel_from_config(train_dir),
            "lexicon": _rel_from_config(lexicon),
        },
        "augment": {
            "enabled": True,
            "rirs_noises_dir": _rel_from_config(rirs),
            "speed_factors": [0.9, 1.0, 1.1],
            "rir_prob": 0.35,
            "noise_prob": 0.5,
            "snr_db_range": [10.0, 25.0],
            "gain_db_range": [-12.0, 6.0],
            "spec_augment": True,
        },
        "model": model,
        "mono": {
            "profile": {
                "profile": "mono",
                "num_ceps": frontend["num_ceps"],
                "delta_order": frontend["delta_order"],
            },
            "max_hours": 5.0,
            "epochs": 4,
            "batch_size": 32,
            "lr": 0.001,
            "min_lr": 0.0002,
            "weight_decay": 0.0001,
            "clip_norm": 5.0,
            "anchor_width": 1.5,
            "realign_from": 2,
            "augment": False,
            "checkpoint_batches": 50,
        },
        "align_clean": {"anchor_width": 1.5, "drop_fraction": 0.015},
        "tree": {
            "max_pdfs": 450,
            "min_frames": 200,
            "min_gain": 0.0,
            "variance_floor": 0.0001,
        },
        "context_ce": {
            "epochs": 1,
            "batch_size": 32,
            "lr": 0.001,
            "min_lr": 0.0002,
            "weight_decay": 0.0001,
            "clip_norm": 5.0,
            "anchor_width": 1.5,
            "realign_from": 1,
            "augment": True,
            "warmup_steps": 50,
            "checkpoint_batches": 50,
        },
        "calib_bn": {"max_utterances": 1500, "batch_size": 32},
        "context_lfmmi": {
            "epochs": 3,
            "batch_size": 16,
            "lr": 0.0003,
            "min_lr": 0.00003,
            "weight_decay": 0.0001,
            "clip_norm": 5.0,
            "xent_weight": 0.1,
            "l2_regularize": 0.00005,
            "l2_mode": "sum",
            "num_workers": 8,
            "augment": True,
            "warmup_steps": 50,
            "checkpoint_batches": 50,
        },
        "decoder": {
            "beam": 14.0,
            "max_active": 3500,
            "lm_scale": 1.0,
            "word_cost": 0.0,
            "min_trailing_silence": 1.0,
        },
    }


def write_configs() -> list[Path]:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    shared = _train_template(
        RUNS_ROOT / "iter1_shared",
        {"num_ceps": 40, "delta_order": 2},
        _base_model(),
    )
    path = CONFIG_DIR / "iter1_shared.json"
    path.write_text(json.dumps(shared, ensure_ascii=False, indent=2), encoding="utf8")
    written.append(path)

    for item in ITER1:
        cfg = _train_template(
            RUNS_ROOT / "iter1" / item["id"],
            {"num_ceps": 40, "delta_order": 2},
            item["model"],
        )
        cfg["hparam"] = {
            "iteration": 1,
            "id": item["id"],
            "factor": item["factor"],
            "value": item["value"],
            "shared_from": _rel_from_config(RUNS_ROOT / "iter1_shared"),
        }
        path = CONFIG_DIR / f"iter1_{item['id']}.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf8")
        written.append(path)

    for item in ITER2:
        cfg = _train_template(
            RUNS_ROOT / "iter2" / item["id"],
            item["frontend"],
            item["model"],
        )
        cfg["hparam"] = {
            "iteration": 2,
            "id": item["id"],
            "factor": item["factor"],
            "value": item["value"],
        }
        path = CONFIG_DIR / f"iter2_{item['id']}.json"
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf8")
        written.append(path)
    print(f"Записано конфигов: {len(written)} в {CONFIG_DIR}")
    return written


def _python() -> str:
    return sys.executable


def _run(cmd: list[str], log_name: str | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    log_f = None
    if log_name:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_f = (LOG_DIR / log_name).open("a", encoding="utf8")
        log_f.write("+ " + " ".join(cmd) + "\n")
        log_f.flush()
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            errors="replace",
            env=env,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            if log_f is not None:
                log_f.write(line)
                log_f.flush()
        rc = proc.wait()
        if rc:
            raise subprocess.CalledProcessError(rc, cmd)
    finally:
        if log_f is not None:
            log_f.close()


def _copy_shared(shared: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("phones.json", "tree.json", "triphone_stats.npz", "clean_report.json"):
        src = shared / name
        if src.is_file():
            shutil.copy2(src, dest / name)
    src_clean = shared / "clean_train"
    dst_clean = dest / "clean_train"
    if src_clean.is_dir():
        if dst_clean.exists():
            shutil.rmtree(dst_clean)
        shutil.copytree(src_clean, dst_clean)


def _train_pipeline(config: Path, stages: str, resume: bool) -> None:
    cmd = [
        _python(),
        "-u",
        "-m",
        "training.train_pipeline",
        "--config",
        str(config),
        "--stage",
        stages,
    ]
    if resume:
        cmd.append("--resume")
    _run(cmd, log_name=f"{config.stem}.log")


def _compile(config: Path, resume: bool = False) -> Path:
    cfg = json.loads(config.read_text(encoding="utf8"))
    run_dir = (config.parent / cfg["run_dir"]).resolve()
    model_id = cfg.get("hparam", {}).get("id", run_dir.name)
    iteration = cfg.get("hparam", {}).get("iteration", 1)
    out_dir = MODELS_ROOT / f"iter{iteration}_{model_id}"
    if resume and (out_dir / "manifest.json").is_file():
        print(f"[skip] бандл уже собран: {out_dir}")
        return out_dir
    dec = cfg.get("decoder", {})
    cmd = [
        _python(),
        "-m",
        "training.compile_bundle",
        "--checkpoint",
        str(run_dir / "context_final.pt"),
        "--tree",
        str(run_dir / "tree.json"),
        "--lm-dir",
        str(DEFAULT_LM),
        "--out",
        str(out_dir),
        "--beam",
        str(dec.get("beam", 14.0)),
        "--max-active",
        str(dec.get("max_active", 3500)),
        "--lm-scale",
        str(dec.get("lm_scale", 1.0)),
        "--word-cost",
        str(dec.get("word_cost", 0.0)),
        "--min-trailing-silence",
        str(dec.get("min_trailing_silence", 1.0)),
    ]
    _run(cmd, log_name=f"compile_{out_dir.name}.log")
    return out_dir


def run_iteration(iteration: int, resume: bool = False) -> None:
    write_configs()
    if not (DEFAULT_OUT / "train" / "wav.scp").is_file():
        raise FileNotFoundError(
            f"нет {DEFAULT_OUT / 'train'}; сначала выполните: python -m training.hparam_study slice"
        )
    if not (DEFAULT_LM / "lm_corpus.txt").is_file():
        raise FileNotFoundError(f"нет LM: {DEFAULT_LM}")

    if iteration == 1:
        shared_cfg = CONFIG_DIR / "iter1_shared.json"
        _train_pipeline(shared_cfg, "mono,align_clean,tree", resume)
        shared_dir = RUNS_ROOT / "iter1_shared"
        for item in ITER1:
            cfg_path = CONFIG_DIR / f"iter1_{item['id']}.json"
            cfg = json.loads(cfg_path.read_text(encoding="utf8"))
            run_dir = (cfg_path.parent / cfg["run_dir"]).resolve()
            _copy_shared(shared_dir, run_dir)
            _train_pipeline(cfg_path, "context_ce,calib_bn,context_lfmmi", resume)
            _compile(cfg_path, resume=resume)
    elif iteration == 2:
        for item in ITER2:
            cfg_path = CONFIG_DIR / f"iter2_{item['id']}.json"
            _train_pipeline(cfg_path, "all", resume)
            _compile(cfg_path, resume=resume)
    else:
        raise ValueError("iteration must be 1 or 2")


def _score_model(model_dir: Path, dev_dir: Path) -> dict:
    from ruasr2 import Model, Stream

    model = Model(str(model_dir))
    wavs, texts = table(dev_dir / "wav.scp"), table(dev_dir / "text")
    word_err = char_err = words = chars = 0
    seconds = elapsed = 0.0
    sdi = np.zeros(3, int)
    n = 0
    for key, rel in wavs.items():
        path = Path(rel)
        if not path.is_absolute():
            path = (dev_dir / path).resolve()
        pcm, sr = sf.read(str(path), dtype="float32")
        if sr != 16000 or np.asarray(pcm).ndim != 1:
            raise ValueError(f"expected mono 16 kHz: {path}")
        samples = np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2")
        stream = Stream(model, endpoint=False)
        t0 = time.perf_counter()
        for i in range(0, len(samples), 1600):
            stream.accept(samples[i : i + 1600])
        hyp = stream.flush()
        elapsed += time.perf_counter() - t0
        seconds += len(samples) / 16000.0
        ref = " ".join(texts[key].lower().replace("ё", "е").split())
        hyp_n = " ".join(hyp.lower().replace("ё", "е").split())
        w = edits(ref.split(), hyp_n.split())
        c = edits(ref, hyp_n)
        word_err += w[0]
        sdi += np.array(w[1:], int)
        char_err += c[0]
        words += max(1, len(ref.split()))
        chars += max(1, len(ref))
        n += 1
    weights = model_dir / "weights.npz"
    n_params = 0
    if weights.is_file():
        with np.load(weights) as data:
            n_params = int(sum(v.size for k, v in data.items() if k.endswith("/W") or k.endswith("/b")))
    meta = json.loads((model_dir / "model.json").read_text(encoding="utf8"))
    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf8"))
    return {
        "utterances": n,
        "wer": round(100.0 * word_err / words, 3),
        "cer": round(100.0 * char_err / chars, 3),
        "sub": int(sdi[0]),
        "del": int(sdi[1]),
        "ins": int(sdi[2]),
        "rtf": round(elapsed / max(seconds, 1e-6), 4),
        "params": n_params,
        "left": meta.get("left"),
        "right": meta.get("right"),
        "frontend": manifest.get("frontend"),
        "pdfs": manifest.get("pdfs"),
    }


def evaluate_all() -> Path:
    dev_dir = DEFAULT_OUT / "dev"
    if not (dev_dir / "wav.scp").is_file():
        raise FileNotFoundError(f"нет dev: {dev_dir}")
    rows = []
    specs = [("iter1", item) for item in ITER1] + [("iter2", item) for item in ITER2]
    for prefix, item in specs:
        model_dir = MODELS_ROOT / f"{prefix}_{item['id']}"
        if not (model_dir / "manifest.json").is_file():
            print(f"[skip] нет модели {model_dir}")
            continue
        metrics = _score_model(model_dir, dev_dir)
        frontend = item.get("frontend", {"num_ceps": 40, "delta_order": 2})
        row = {
            "iteration": 1 if prefix == "iter1" else 2,
            "id": item["id"],
            "factor": item["factor"],
            "value": item["value"],
            "frontend_id": frontend_id(frontend["num_ceps"], frontend["delta_order"]),
            "model_dir": str(model_dir),
            **metrics,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    out = RUNS_ROOT / "summary.csv"
    if rows:
        with out.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        (RUNS_ROOT / "summary.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8"
        )
        report = [
            "# Сводка скрининга TDNN-F",
            "",
            "Декодер одинаковый: `lm_scale=1.0`, `word_cost=0.0`, `beam=14`.",
            "",
            "| iter | id | frontend | WER | CER | RTF | params |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
        for row in rows:
            report.append(
                "| {iteration} | {id} | {frontend_id} | {wer} | {cer} | {rtf} | {params} |".format(
                    **row
                )
            )
        (RUNS_ROOT / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")
    print(f"Сводка: {out}")
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Скрининг гиперпараметров TDNN-F")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("slice", help="нарезать 5 ч train / 30 мин dev из corpus_250h")
    s.add_argument("--src", default=str(DEFAULT_SRC))
    s.add_argument("--out", default=str(DEFAULT_OUT))
    s.add_argument("--train-hours", type=float, default=TRAIN_HOURS)
    s.add_argument("--dev-minutes", type=float, default=DEV_MINUTES)
    sub.add_parser("write-configs", help="записать JSON-конфиги итераций 1 и 2")
    r = sub.add_parser("run", help="обучить и собрать модели выбранной итерации")
    r.add_argument("--iteration", type=int, choices=(1, 2), required=True)
    r.add_argument("--resume", action="store_true")
    sub.add_parser("eval", help="посчитать WER/CER/RTF и summary.csv")
    a = sub.add_parser("all", help="slice + iter1 + iter2 + eval")
    a.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.cmd == "slice":
        slice_corpus(Path(args.src), Path(args.out), args.train_hours, args.dev_minutes)
    elif args.cmd == "write-configs":
        write_configs()
    elif args.cmd == "run":
        run_iteration(args.iteration, resume=args.resume)
    elif args.cmd == "eval":
        evaluate_all()
    elif args.cmd == "all":
        slice_corpus()
        run_iteration(1, resume=args.resume)
        run_iteration(2, resume=args.resume)
        evaluate_all()


if __name__ == "__main__":
    main()
