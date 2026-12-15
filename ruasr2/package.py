"""Versioned acoustic model bundle."""

import hashlib
import json
from pathlib import Path

import numpy as np

FILES = (
    "arcs.npy",
    "offsets.npy",
    "final.npy",
    "model.json",
    "weights.npz",
    "transition.npz",
    "words.txt",
)
FRONTEND = "pcm16-16000-mfcc40-25ms-10ms-povey-v1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(directory, family, phones, extra=()):
    p = Path(directory)
    with np.load(p / "transition.npz") as tr:
        pdfs = int(tr["pdf"].max()) + 1
    manifest = {
        "version": 1,
        "frontend": FRONTEND,
        "family": family,
        "phones": phones,
        "pdfs": pdfs,
        "subsampling": 3,
        "files": {
            name: {"size": (p / name).stat().st_size, "sha256": digest(p / name)}
            for name in (*FILES, *extra)
        },
    }
    (p / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf8"
    )


def validate(directory, full=False):
    p = Path(directory)
    m = json.loads((p / "manifest.json").read_text(encoding="utf8"))
    if m["family"] not in ("chain-context", "monophone-tdnnf", "context-tdnnf") or (
        m["version"],
        m["frontend"],
        m["subsampling"],
    ) != (1, FRONTEND, 3):
        raise ValueError("incompatible model version or frontend")
    required = set(FILES)
    if m["family"] == "context-tdnnf":
        required.update(("tree.json", "lexicon.txt", "lm.arpa"))
    if not required.issubset(m["files"]):
        raise ValueError("incomplete bundle")
    for name, item in m["files"].items():
        if Path(name).name != name or (p / name).stat().st_size != item["size"]:
            raise ValueError(f"invalid file {name}")
        if full and digest(p / name) != item["sha256"]:
            raise ValueError(f"checksum mismatch {name}")
    return m
