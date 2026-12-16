"""Interpolated bigram model and a compact best-path word graph."""

import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from math import isfinite, log, log10
from pathlib import Path

import numpy as np

from .context import contexts, lookup, pdf_parents
from .g2p import SIL, g2p_variants, g2p_word, is_russian_word, normalize_text
from .package import seal, validate


def lexicon(sentences, override=None):
    custom = defaultdict(list)
    if override:
        for line in Path(override).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            word, *ph = line.lower().split()
            if not ph or SIL in ph:
                raise ValueError("bad pronunciation " + line)
            if ph not in custom[word]:
                custom[word].append(ph)
    entries = {}
    for w in sorted({w for s in sentences for w in s}):
        entries[w] = custom.get(w) or [g2p_word(w)]
        if not entries[w][0]:
            raise ValueError("missing pronunciation " + w)
    phones = [SIL] + sorted(
        {p for variants in entries.values() for seq in variants for p in seq}
    )
    ids = {p: i for i, p in enumerate(phones)}
    return phones, {w: [[ids[p] for p in seq] for seq in v] for w, v in entries.items()}


def bigram(sentences, path, min_bigram_count=1, discount=0.75):
    # Interpolated Kneser-Ney with a single absolute discount and optional pruning.
    if min_bigram_count < 1:
        raise ValueError("min_bigram_count must be >= 1")
    if not (0.0 < discount < 1.0):
        raise ValueError("discount must be in (0, 1)")
    counts = defaultdict(Counter)
    for sent in sentences:
        if not sent:
            continue
        for a, b in zip(["<s>"] + sent, sent + ["</s>"]):
            counts[a][b] += 1
    if not counts:
        raise ValueError("empty sentences for bigram model")
    predecessors = Counter(b for row in counts.values() for b in row)
    unigram = {b: n / predecessors.total() for b, n in predecessors.items()}
    explicit, backoff = {}, {}
    for a, row in counts.items():
        total = row.total()
        if min_bigram_count == 1:
            backoff[a] = discount * len(row) / total
            explicit[a] = {
                b: (n - discount) / total + backoff[a] * unigram[b]
                for b, n in row.items()
            }
        else:
            kept = {b: n for b, n in row.items() if n >= min_bigram_count}
            kept_mass = sum(max(n - discount, 0.0) for n in kept.values())
            backoff[a] = (total - kept_mass) / total
            explicit[a] = {
                b: max(n - discount, 0.0) / total + backoff[a] * unigram[b]
                for b, n in kept.items()
            }
    num_2grams = sum(len(row) for row in explicit.values())
    path = Path(path)
    with path.open("w", encoding="utf8") as f:
        f.write(
            f"\\data\\\nngram 1={len(unigram) + 1}\nngram 2={num_2grams}\n\n\\1-grams:\n"
        )
        for w, p in {"<s>": 1e-99, **unigram}.items():
            f.write(f"{log10(p):.10f}\t{w}\t{log10(backoff.get(w, 1)):.10f}\n")
        f.write("\n\\2-grams:\n")
        for a, row in explicit.items():
            for b, p in row.items():
                f.write(f"{log10(p):.10f}\t{a} {b}\n")
        f.write("\n\\end\\\n")
    return unigram, explicit, backoff


def compile_word_graph(
    path,
    phones,
    lex,
    sentences,
    decoder,
    tree=None,
    min_bigram_count=1,
    discount=0.75,
):
    """Compile words.txt, lexicon.txt, lm.arpa, flat WFST arrays and transition.npz."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    words = sorted(lex)
    unigrams, explicit, bow = bigram(
        sentences,
        path / "lm.arpa",
        min_bigram_count=min_bigram_count,
        discount=discount,
    )
    ids = {w: i + 1 for i, w in enumerate(words)}
    (path / "words.txt").write_text(
        "<eps> 0\n" + "".join(f"{w} {i}\n" for w, i in ids.items()), encoding="utf8"
    )
    (path / "lexicon.txt").write_text(
        "".join(
            w + " " + " ".join(phones[p] for p in seq) + "\n"
            for w in words
            for seq in lex[w]
        ),
        encoding="utf8",
    )
    # Boundary 0 = BOS, 1..V = previous word. One shared unigram fallback.
    fallback = len(words) + 1
    arcs = [[] for _ in range(fallback + 1)]
    final = [np.inf] * len(arcs)

    def state():
        arcs.append([])
        final.append(np.inf)
        return len(arcs) - 1

    def arc(src, dst, tid=0, word=0, cost=0.0):
        arcs[src].append((tid, word, cost, dst))

    # Share pronunciation prefixes within each LM history. The fallback
    # trie is shared across histories; explicit continuations have their
    # own sparse tries. Push the cheapest reachable word cost to each
    # prefix. Differences telescope, including pronunciation penalties.
    scale = decoder["lm_scale"]
    for w, src in {"<s>": 0, **ids}.items():
        arc(src, src, 2, cost=log(2))
        arc(src, fallback, cost=-scale * log(bow.get(w, 1.0)))

    history_rows = [(fallback, unigrams)] + [
        (ids[w] if w in ids else 0, r)
        for w, r in explicit.items()
        if r and (w == "<s>" or w in ids)
    ]
    for src, row in history_rows:
        # A node represents a consumed prefix, not an emitting state.
        children = {}
        potential = {}
        terminals = []
        root = state()
        arc(src, root)
        for w, p in row.items():
            if w == "</s>":
                final[src] = -scale * log(p)
                continue
            cost = -scale * log(p) + decoder["word_cost"] + log(len(lex[w]))
            for seq in lex[w]:
                node = root
                labels = seq if tree is None else [lookup(tree, k) for k in contexts(seq)]
                for phone in labels:
                    key = (node, phone)
                    if key not in children:
                        emit, end = state(), state()
                        children[key] = end
                        potential[end] = np.inf
                        arc(node, emit)
                        arc(emit, emit, 2 * phone + 1, cost=log(2))
                        arc(emit, end, 2 * phone + 2, cost=log(2))
                    node = children[key]
                    potential[node] = min(potential[node], cost)
                terminals.append((node, ids[w], cost))
        # If every word costs more than the beam, silence alone survives
        # the initial epsilon closure. Defer the common excess by one
        # phone so the first acoustic observation can compete with silence.
        cheapest = min((c for _, _, c in terminals), default=0.0)
        if cheapest >= decoder["beam"]:
            excess = cheapest - 0.5 * decoder["beam"]
            for (parent, _), end in children.items():
                if parent == root:
                    potential[end] -= excess
        potential[root] = 0.0
        for node in potential:
            for i, (_, _, _, emit) in enumerate(arcs[node]):
                end = arcs[emit][1][3]
                arcs[node][i] = (0, 0, potential[end] - potential[node], emit)
        for node, wid, cost in terminals:
            arc(node, wid, word=wid, cost=cost - potential[node])
    offsets = np.cumsum([0] + [len(a) for a in arcs], dtype=np.int32)
    matrix = np.zeros((offsets[-1], 4), np.int32)
    for i, edges in enumerate(arcs):
        for j, (tid, w, cost, dst) in enumerate(edges, int(offsets[i])):
            matrix[j] = tid, w, np.float32(cost).view("i4"), dst
    np.save(path / "arcs.npy", matrix)
    np.save(path / "offsets.npy", offsets)
    np.save(path / "final.npy", np.float32(final))
    parents = np.arange(len(phones), dtype=np.int32) if tree is None else pdf_parents(tree)
    pdf = np.repeat(np.arange(len(parents), dtype=np.int32), 2)
    np.savez(
        path / "transition.npz",
        pdf=np.r_[np.int32(-1), pdf],
        phone=np.r_[np.int32(0), np.repeat(parents + 1, 2)],
    )
    return {
        "words": len(words),
        "states": len(final),
        "arcs": int(offsets[-1]),
    }


def export(
    path,
    net,
    phones,
    lex,
    sentences,
    decoder,
    tree=None,
    min_bigram_count=1,
    discount=0.75,
):
    path = Path(path)
    compile_word_graph(
        path,
        phones,
        lex,
        sentences,
        decoder,
        tree=tree,
        min_bigram_count=min_bigram_count,
        discount=discount,
    )
    cfg = {
        "frame-subsampling-factor": "3",
        "endpoint.silence-phones": "1",
        "endpoint.rule3.min-trailing-silence": str(
            decoder.get("min_trailing_silence", 1)
        ),
        "acoustic-scale": "1",
        "beam": str(decoder["beam"]),
        "min-active": "0",
        "max-active": str(decoder["max_active"]),
    }
    meta = dict(start=0, config=cfg, **net.metadata())
    (path / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    np.savez(
        path / "weights.npz",
        **{k: v.astype("f") for k, v in {**net.params, **net.stats}.items()},
    )
    extras = ("lexicon.txt", "lm.arpa")
    family = "monophone-tdnnf"
    if tree is not None:
        (path / "tree.json").write_text(json.dumps(tree), encoding="utf8")
        extras += ("tree.json",)
        family = "context-tdnnf"
    seal(path, family, ["<eps>"] + phones, extras)


def repack_graph(
    model_dir,
    out_dir,
    lm_text,
    lexicon_path=None,
    max_vocab=75000,
    min_bigram_count=2,
    discount=0.75,
    decoder=None,
    max_variants=2,
):
    """Пересобирает словарь, lm.arpa и плоский WFST для обученной модели ruasr2.

    Поддерживаются семейства ``monophone-tdnnf`` и ``context-tdnnf``.
    Веса акустической сети (``weights.npz``) и дерево трифонов (``tree.json``)
    переносятся без изменений.
    """
    src_dir = Path(model_dir)
    dst_dir = Path(out_dir)
    manifest = validate(src_dir, full=True)
    family = manifest["family"]
    if family not in ("monophone-tdnnf", "context-tdnnf"):
        raise ValueError(
            f"repack_graph supports only monophone-tdnnf and context-tdnnf, got {family}"
        )

    phones = manifest["phones"][1:]  # без ведущего "<eps>"
    phone_to_id = {p: i for i, p in enumerate(phones)}
    tree = None
    if family == "context-tdnnf":
        tree = json.loads((src_dir / "tree.json").read_text(encoding="utf8"))
        expected_pdfs = len(pdf_parents(tree))
    else:
        expected_pdfs = len(phones)
    if expected_pdfs != manifest["pdfs"]:
        raise ValueError("model PDF count disagrees with phones/tree")

    meta = json.loads((src_dir / "model.json").read_text(encoding="utf8"))
    cfg = dict(meta["config"])
    dec_override = decoder or {}
    dec = {
        "beam": float(dec_override.get("beam", cfg.get("beam", 10))),
        "max_active": int(dec_override.get("max_active", cfg.get("max-active", 3000))),
        "lm_scale": float(dec_override.get("lm_scale", 1.0)),
        "word_cost": float(dec_override.get("word_cost", 0.0)),
        "min_trailing_silence": float(
            dec_override.get(
                "min_trailing_silence",
                cfg.get("endpoint.rule3.min-trailing-silence", "1"),
            )
        ),
    }
    if not (
        isfinite(dec["beam"])
        and dec["beam"] > 0
        and dec["max_active"] > 0
        and isfinite(dec["lm_scale"])
        and dec["lm_scale"] > 0
        and isfinite(dec["word_cost"])
        and isfinite(dec["min_trailing_silence"])
        and dec["min_trailing_silence"] >= 0
    ):
        raise ValueError("invalid decoder parameters")
    cfg["beam"] = str(dec["beam"])
    cfg["max-active"] = str(dec["max_active"])
    cfg["acoustic-scale"] = "1"
    cfg["endpoint.rule3.min-trailing-silence"] = str(dec["min_trailing_silence"])
    meta["config"] = cfg

    # Загружаем внешний словарь произношений (если задан), отфильтровывая несовместимые фонемы.
    custom: dict[str, list[list[str]]] = defaultdict(list)
    if lexicon_path is not None:
        for line in Path(lexicon_path).read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            word, *ph = line.lower().split()
            if not ph or SIL in ph:
                continue
            if all(p in phone_to_id for p in ph) and ph not in custom[word]:
                custom[word].append(ph)

    # Читаем корпус текстов и строим словарь допустимых слов.
    raw_sentences: list[list[str]] = []
    word_counts: Counter = Counter()
    word_prons: dict[str, list[list[str]]] = {}

    def _resolve_prons(w: str) -> list[list[str]]:
        if w in word_prons:
            return word_prons[w]
        prons = custom.get(w)
        if not prons and is_russian_word(w):
            prons = [
                seq
                for seq in g2p_variants(w, max_variants=max_variants)
                if seq and all(p in phone_to_id for p in seq)
            ]
        word_prons[w] = prons or []
        return word_prons[w]

    with Path(lm_text).open(encoding="utf-8-sig") as f:
        for line in f:
            toks = normalize_text(line)
            if not toks:
                continue
            raw_sentences.append(toks)
            for w in toks:
                if _resolve_prons(w):
                    word_counts[w] += 1

    if not word_counts:
        raise ValueError("no valid Russian words with pronunciations found in lm_text")

    if max_vocab is not None and max_vocab < 1:
        raise ValueError("max_vocab must be >= 1")
    sorted_words = sorted(word_counts, key=lambda w: (-word_counts[w], w))
    if max_vocab is not None:
        vocab = set(sorted_words[:max_vocab])
    else:
        vocab = set(sorted_words)

    # Оставляем предложения без OOV, чтобы не склеивать ложные биграммы.
    sentences = [s for s in raw_sentences if all(w in vocab for w in s)]
    if not sentences:
        # Fallback для очень узкого max_vocab: оставляем только in-vocab токены.
        sentences = [
            [w for w in s if w in vocab] for s in raw_sentences
        ]
        sentences = [s for s in sentences if s]
    if not sentences:
        raise ValueError("no in-vocabulary sentences left after filtering")

    used_words = sorted({w for s in sentences for w in s})
    lex_ids = {
        w: [[phone_to_id[p] for p in seq] for seq in word_prons[w]]
        for w in used_words
    }

    dst_dir.mkdir(parents=True, exist_ok=True)
    in_place = src_dir.resolve() == dst_dir.resolve()
    work_dir = dst_dir
    tmp_ctx = (
        tempfile.TemporaryDirectory(dir=dst_dir.parent, prefix=".repack_")
        if in_place
        else None
    )
    try:
        if tmp_ctx is not None:
            work_dir = Path(tmp_ctx.name)
        shutil.copy2(src_dir / "weights.npz", work_dir / "weights.npz")

        stats = compile_word_graph(
            work_dir,
            phones,
            lex_ids,
            sentences,
            dec,
            tree=tree,
            min_bigram_count=min_bigram_count,
            discount=discount,
        )
        (work_dir / "model.json").write_text(
            json.dumps(meta, indent=2), encoding="utf8"
        )
        extras = ("lexicon.txt", "lm.arpa")
        if tree is not None:
            (work_dir / "tree.json").write_text(json.dumps(tree), encoding="utf8")
            extras += ("tree.json",)
        seal(work_dir, family, ["<eps>"] + phones, extras)
        validate(work_dir, full=True)

        if in_place:
            for item in work_dir.iterdir():
                os.replace(item, dst_dir / item.name)
            validate(dst_dir, full=True)
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    stats["sentences"] = len(sentences)
    stats["family"] = family
    return stats
