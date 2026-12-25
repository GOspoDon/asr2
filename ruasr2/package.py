"""Versioned acoustic model bundle."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .frontend import LEGACY_FRONTEND, frontend_id, is_supported_frontend, parse_frontend

FILES = (
    "arcs.npy",
    "offsets.npy",
    "final.npy",
    "model.json",
    "weights.npz",
    "transition.npz",
    "words.txt",
)
FRONTEND = LEGACY_FRONTEND


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def seal(directory, family, phones, extra=(), frontend=None):
    p = Path(directory)
    with np.load(p / "transition.npz") as tr:
        pdfs = int(tr["pdf"].max()) + 1
    if frontend is None:
        manifest_path = p / "manifest.json"
        if manifest_path.is_file():
            frontend = json.loads(manifest_path.read_text(encoding="utf8")).get(
                "frontend", FRONTEND
            )
        else:
            meta_path = p / "model.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf8"))
                network = meta.get("network") or {}
                frontend = frontend_id(
                    network.get("num_ceps", 40), network.get("delta_order", 2)
                )
            else:
                frontend = FRONTEND
    if not is_supported_frontend(frontend):
        raise ValueError(f"unsupported frontend {frontend!r}")
    manifest = {
        "version": 1,
        "frontend": frontend,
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
        m["subsampling"],
    ) != (1, 3) or not is_supported_frontend(m["frontend"]):
        raise ValueError("incompatible model version or frontend")
    parse_frontend(m["frontend"])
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
