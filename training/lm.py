"""Adapt an OpenFST ngram v4 graph while keeping its emitting word inventory."""

from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import shutil
import struct
import tempfile

import numpy as np

from ruasr2 import Model
from ruasr2.g2p import normalize_text
from ruasr2.openfst import header, ngram


def bitmap(f, bits):
    np.packbits(np.pad(bits, (0, -len(bits) % 64)), bitorder="little").tofile(f)


def offsets(f, values):
    bits = np.ones(values[-1] + len(values), dtype="u1")
    bits[np.asarray(values) + np.arange(len(values))] = 0
    bitmap(f, bits)


def replace_graph(src, dst, text, strength):
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError("positive prior strength required")
    _, words, lm = ngram(src)
    end = lm[1][1]
    ids = {words[i]: int(i) for i in lm[3][:end]}
    counts = defaultdict(Counter)
    with text.open(encoding="utf-8-sig") as corpus:
        for i, line in enumerate(corpus, 1):
            tokens = normalize_text(line)
            if not tokens:
                continue
            prev = 0
            for word in tokens:
                if word not in ids:
                    raise ValueError(
                        f"line {i}: {word} needs a new pronunciation and graph rebuild"
                    )
                counts[prev][ids[word]] += 1
                prev = ids[word]
            counts[prev][-1] += 1
    if not counts:
        raise ValueError("empty corpus")
    # Interpolate observed bigrams with the original normalized unigram distribution.
    labels = lm[3][:end].tolist()
    costs = lm[5][:end].tolist()
    prior = dict(zip(labels, costs))
    prior[-1] = float(lm[-1][0])
    contexts = [-1] + sorted(counts)
    n = len(contexts)
    future = [0, end]
    final = [prior[-1]]
    mask = [1]
    backoff = [math.inf]
    for history in contexts[1:]:
        row = counts[history]
        total = row.total() + strength
        backoff.append(math.log(total / strength))
        mask.append(int(-1 in row))
        for word, count in sorted(row.items()):
            cost = math.log(total / (count + strength * math.exp(-prior[word])))
            if word == -1:
                final.append(cost)
            else:
                labels.append(word)
                costs.append(cost)
        future.append(len(labels))
    with src.open("rb") as f:
        header(f, "ngram")
        size = f.tell()
        f.seek(0)
        prefix = bytearray(f.read(size))
    # Magic, length-prefixed type and arc names, version, flags, properties.
    pos = struct.calcsize("<II5sI8siiQ")
    struct.pack_into("<qqq", prefix, pos, 1, n, 0)
    with dst.open("wb") as f:
        f.write(prefix)
        f.write(struct.pack("<QQQ", n, len(labels), len(final)))
        offsets(f, [1] + [n] * n)
        offsets(f, future)
        bitmap(f, np.array(mask, dtype="u1"))
        for values, dtype in (
            (contexts + [0], "<i4"),
            (labels, "<i4"),
            (backoff + [0], "<f4"),
            (final, "<f4"),
            (costs + [0], "<f4"),
        ):
            np.asarray(values, dtype=dtype).tofile(f)
    if ngram(dst)[1] != words:
        raise ValueError("symbol table mismatch")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def adapt(model, text, output, strength=10.0):
    model, text, output = map(lambda p: Path(p).resolve(), (model, text, output))
    if output.exists() or output.is_relative_to(model):
        raise ValueError("choose a new directory outside the source model")
    graph = Path("graph/Gr.fst")
    if not (model / graph).is_file() or (model / "graph/HCLG.fst").exists():
        raise ValueError(
            "requires HCLr and Gr ngram v4; static HCLG needs graph rebuild"
        )
    Model(model)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "bundle"
        shutil.copytree(model, bundle)
        (bundle / graph).unlink()
        replace_graph(model / graph, bundle / graph, text, strength)
        for folder in ("am", "ivector", "graph"):
            for path in (model / folder).rglob("*"):
                rel = path.relative_to(model)
                if (
                    path.is_file()
                    and rel != graph
                    and checksum(path) != checksum(bundle / rel)
                ):
                    raise ValueError(f"unexpected change: {rel}")
        Model(bundle)
        bundle.rename(output)
    print(checksum(output / "am/final.mdl"))
