"""Convert JSONL to Kaldi tables and a pronunciation dictionary."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ruasr2.g2p import g2p_word, normalize_text


def write(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{line}\n" for line in lines), encoding="utf8", newline="\n"
    )


def prepare(root, manifest, extra=None):
    seen, splits, lex, rejected = set(), {}, {}, []
    tables = defaultdict(lambda: defaultdict(list))
    lm = []
    for i, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        row = json.loads(line)
        speaker = str(row["speaker"]).strip()
        sp = "s" + hashlib.sha256(speaker.encode()).hexdigest()[:16]
        split = row.get("split", "train")
        if (
            not speaker
            or split not in ("train", "dev", "test")
            or splits.setdefault(sp, split) != split
        ):
            raise ValueError(f"line {i}: invalid speaker or split leakage")
        words = normalize_text(row["text"])
        phones = {w: g2p_word(w) for w in words}
        if not words or not all(phones.values()):
            rejected.append(f"{i} transcript")
            continue
        x, rate = sf.read(
            manifest.parent / row["audio"], always_2d=True, dtype="float32"
        )
        x = x.mean(axis=1)
        if not (
            0.25 <= len(x) / rate <= 30
            and np.isfinite(x).all()
            and np.max(abs(x)) > 0.001
            and np.mean(abs(x) >= 0.999) < 0.01
        ):
            rejected.append(f"{i} signal")
            continue
        pcm = np.clip(
            np.rint(resample_poly(x, 16000, rate) * 32768), -32768, 32767
        ).astype("<i2")
        key = hashlib.sha256(pcm.tobytes()).hexdigest()
        if key in seen:
            rejected.append(f"{i} duplicate")
            continue
        seen.add(key)
        uid = sp + "-" + key[:24]
        path = root / "wav" / (uid + ".wav")
        path.parent.mkdir(exist_ok=True, parents=True)
        sf.write(path, pcm, 16000)
        t = tables[split]
        t["wav.scp"].append(f"{uid} {path.as_posix()}")
        t["text"].append(uid + " " + " ".join(words))
        t["utt2spk"].append(f"{uid} {sp}")
        if split == "train":
            lex.update(phones)
            lm.append(" ".join(words))
    write(root / "rejected.txt", rejected)
    if not lm:
        raise ValueError("no usable training audio")
    if extra:
        for line in extra.read_text(encoding="utf8").splitlines():
            words = normalize_text(line)
            phones = {w: g2p_word(w) for w in words}
            if words and all(phones.values()):
                lex.update(phones)
                lm.append(" ".join(words))
    for split, t in tables.items():
        by_sp = defaultdict(list)
        for pair in sorted(t["utt2spk"]):
            uid, sp = pair.split()
            by_sp[sp].append(uid)
        t["spk2utt"] = [" ".join([sp] + ids) for sp, ids in by_sp.items()]
        for name, rows in t.items():
            write(root / "data" / split / name, sorted(rows))
    write(root / "lm.txt", lm)
    d = root / "dict"
    write(
        d / "lexicon.txt",
        ["<unk> SPN"] + [w + " " + " ".join(p) for w, p in sorted(lex.items())],
    )
    write(d / "nonsilence_phones.txt", sorted({p for seq in lex.values() for p in seq}))
    write(d / "silence_phones.txt", ["SIL", "SPN"])
    write(d / "optional_silence.txt", ["SIL"])
    write(d / "extra_questions.txt", [])
    write(root / "conf/mfcc.conf", ["--use-energy=false", "--sample-frequency=16000"])
    write(
        root / "conf/hi.conf",
        [
            "--use-energy=false",
            "--sample-frequency=16000",
            "--num-mel-bins=40",
            "--num-ceps=40",
            "--low-freq=20",
            "--high-freq=7600",
        ],
    )
