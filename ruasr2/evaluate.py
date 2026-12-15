"""Dataset IO and diagnostics. No reference recognizer is imported here."""

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from .g2p import g2p_word, normalize_text
from .objective import context_loop, phone_loop, transcript, viterbi
from .context import pdf_parents


def audio(path):
    x, sr = sf.read(path, dtype="float32")
    if sr != 16000 or x.ndim != 1:
        raise ValueError("expected mono 16 kHz WAV")
    return np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2")


def table(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        key, value = line.split(maxsplit=1)
        if key in rows:
            raise ValueError(f"duplicate {key} in {path}")
        rows[key] = value.strip()
    if not rows:
        raise ValueError(f"empty table {path}")
    return rows


def corpus(folder):
    folder = Path(folder)
    paths, refs = table(folder / "wav.scp"), table(folder / "text")
    if paths.keys() != refs.keys():
        raise ValueError("wav.scp/text IDs differ")
    if (folder / "utt2spk").exists() and table(
        folder / "utt2spk"
    ).keys() != refs.keys():
        raise ValueError("utt2spk IDs differ")
    return [(key, refs[key], folder / path) for key, path in paths.items()]


def dataset(folder):
    for key, ref, path in corpus(folder):
        yield key, ref, audio(path)


def edits(ref, hyp):
    row = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, a in enumerate(ref):
        prev, row = row, [(i + 1, 0, i + 1, 0)]
        for j, b in enumerate(hyp):
            if a == b:
                row.append(prev[j])
                continue
            choices = (prev[j], prev[j + 1], row[-1])
            k = min(range(3), key=lambda k: choices[k][0])
            r = list(choices[k])
            r[0] += 1
            r[k + 1] += 1
            row.append(tuple(r))
    return row[-1]


def summary(rows):
    words = chars = seconds = elapsed = singles = exact = 0
    errors = np.zeros(4, int)
    char_errors = 0
    delays = []
    for r in rows:
        a, b = [
            " ".join(r[k].lower().replace("ё", "е").split()) for k in ("ref", "hyp")
        ]
        errors += edits(a.split(), b.split())
        char_errors += edits(a, b)[0]
        words += len(a.split())
        chars += len(a)
        seconds += r["seconds"]
        elapsed += r["elapsed"]
        if r["partial"] is not None:
            delays.append(r["partial"])
        if len(a.split()) == 1:
            singles += 1
            exact += int(a == b)
    print(
        "N",
        len(rows),
        "WER CER",
        round(100 * errors[0] / words, 2),
        round(100 * char_errors / chars, 2),
        "SDI",
        *errors[1:],
        "exact",
        exact,
        singles,
        "RTF",
        round(elapsed / seconds, 3),
        "partial audio s",
        np.median(delays) if delays else None,
        "count",
        len(delays),
        flush=True,
    )


def context_metadata(model):
    names = model.manifest["phones"][1:]
    lex = defaultdict(list)
    for line in (model.directory / "lexicon.txt").read_text(encoding="utf8").splitlines():
        word, *seq = line.split()
        lex[word].append([names.index(p) for p in seq])
    if model.manifest["family"] == "monophone-tdnnf":
        tree = {"roots": [{"pdf": i} for i in range(len(names))], "pdf_count": len(names)}
    else:
        tree = json.loads((model.directory / "tree.json").read_text(encoding="utf8"))
    return names, lex, tree


def evaluate(model, folder, out=None, loop=False):
    from . import Stream

    path = Path(folder) / "phones"
    refs = table(path) if path.exists() else {}
    if refs:
        if refs.keys() != table(Path(folder) / "text").keys():
            raise ValueError("phones/text IDs differ")
        allowed = set(model.manifest["phones"][1:]) - {"sil"}
        unknown = {p for line in refs.values() for p in line.split()} - allowed
        if unknown:
            raise ValueError(f"unknown reference phones: {sorted(unknown)}")
    stream = Stream(model, False, bool(refs))
    vocab = set(model.words.values())
    if loop:
        family = model.manifest["family"]
        names = model.manifest["phones"][1:]
        if family == "context-tdnnf" or (family == "monophone-tdnnf" and loop == "context"):
            names, lex, tree = context_metadata(model)
            graph = context_loop(lex, len(names), tree)
            parents = pdf_parents(tree)
        elif family == "monophone-tdnnf":
            graph = phone_loop(model.manifest["pdfs"])
            parents = np.arange(len(names))
        else:
            raise ValueError("phone loop requires an independently trained model")
    counts = np.zeros(4, int)
    phone_count = loop_count = 0
    pe = pn = 0
    rows = []
    for key, ref, x in dataset(folder):
        start = time.perf_counter()
        first = None
        for i in range(0, len(x), 1600):
            stream.accept(x[i : i + 1600])
            if first is None and stream.partial():
                first = min(i + 1600, len(x)) / 16000
        hyp = stream.flush()
        rows.append(
            {
                "key": key,
                "ref": ref,
                "hyp": hyp,
                "seconds": len(x) / 16000,
                "elapsed": time.perf_counter() - start,
                "partial": first,
            }
        )
        if refs:
            truth = refs[key].split()
            pe += edits(truth, stream.last_phones)[0]
            pn += len(truth)
            rows[-1]["phones"] = stream.last_phones
        rows[-1]["oov"] = sum(w not in vocab for w in ref.lower().split())
        if loop and len(x) >= 400:
            scores = model.acoustic_scores(x)
            labels, starts = viterbi(scores, graph)
            predicted = [names[i] for i in parents[labels[starts]] if i]
            rows[-1]["loop"] = predicted
            if not refs:
                parts = [g2p_word(w) for w in normalize_text(ref)]
                if not all(parts):
                    continue
                truth = [p for seq in parts for p in seq]
            rows[-1]["phone_ref"] = truth
            counts += edits(truth, predicted)
            phone_count += len(truth)
            loop_count += 1
    if pn:
        print("PER", round(100 * pe / pn, 2))
    if out:
        Path(out).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    summary(rows)
    known = [r for r in rows if not r["oov"]]
    print(
        "OOV",
        sum(r["oov"] for r in rows),
        "/",
        sum(len(r["ref"].split()) for r in rows),
    )
    if known:
        print("in-vocabulary", end=" ")
        summary(known)
    if phone_count:
        print(
            "loop",
            "phones" if refs else "G2P proxy",
            loop_count,
            "PER",
            round(100 * counts[0] / phone_count, 2),
            "SDI",
            *counts[1:],
            "N",
            phone_count,
        )


def alignment_stats(model, folder, out=None):
    """Measure forced occupancy and unconstrained PDF winners separately."""
    family = model.manifest["family"]
    if family not in ("monophone-tdnnf", "context-tdnnf"):
        raise ValueError("alignment requires an independently trained model")
    names = model.manifest["phones"][1:]
    lex = defaultdict(list)
    for line in (
        (model.directory / "lexicon.txt").read_text(encoding="utf8").splitlines()
    ):
        word, *seq = line.split()
        lex[word].append([names.index(p) for p in seq])
    tree = None
    if family == "context-tdnnf":
        names, lex, tree = context_metadata(model)
    parents = pdf_parents(tree) if tree is not None else np.arange(len(names))
    occupancy = np.zeros(len(parents), int)
    winners = np.zeros_like(occupancy)
    durations = {p: Counter() for p in names}
    failures = {}
    for key, ref, x in dataset(folder):
        words = normalize_text(ref)
        if len(x) < 400 or not words or any(w not in lex for w in words):
            failures[key] = "short, empty or OOV"
            continue
        scores = model.acoustic_scores(x)
        try:
            labels, starts = viterbi(scores, transcript(words, lex, len(names), tree=tree))
        except ValueError as exc:
            failures[key] = str(exc)
            continue
        winners += np.bincount(scores.argmax(1), minlength=len(parents))
        occupancy += np.bincount(labels, minlength=len(parents))
        lengths = np.diff(np.r_[np.flatnonzero(starts), len(labels)])
        for i, n in zip(labels[starts], lengths):
            durations[names[parents[i]]][int(n)] += 1
    result = {
        "failed": failures,
        "pdf_phones": [names[i] for i in parents],
        "durations": durations,
        "occupancy": dict(zip(map(str, range(len(parents))) if tree is not None else names, occupancy.tolist())),
        "winners": dict(zip(map(str, range(len(parents))) if tree is not None else names, winners.tolist())),
    }
    if out:
        Path(out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
    print(
        "frames",
        occupancy.sum(),
        "active PDFs",
        np.count_nonzero(occupancy),
        "winning PDFs",
        np.count_nonzero(winners),
        "errors",
        len(failures),
    )
