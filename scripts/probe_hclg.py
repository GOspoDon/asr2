"""Read-only local HCLG experiments. Run as python -m scripts.probe_hclg."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import math
from collections import Counter

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from threadpoolctl import threadpool_limits

from ruasr2 import Model
from ruasr2.decoder import Decoder
from ruasr2.kaldi import Reader
from ruasr2.rescore import Baseline
from training.lm import adapt, checksum

SMALL = Path("models/vosk-model-small-ru-0.22")
BIG = Path("../vosk-model-ru-0.42")
RU = Path("models/russian")


def phone_loop(m):
    # One shared boundary and one state per transition-state tuple.
    # Odd TID repeats, even TID exits. No context or lexical constraints.
    odd = np.arange(1, len(m.phone), 2)
    assert np.array_equal(m.phone[odd], m.phone[odd + 1])
    n = len(odd)
    arcs = np.zeros((4 * n, 4), "i")
    for block in (arcs[:2*n], arcs[2*n:]):
        block[:, 0] = np.arange(1, 2*n + 1)
        block[::2, 3] = np.arange(1, n + 1)
        block[1::2, 1] = m.phone[odd]
        block[1::2, 2].view("f")[:] = 2.0
    return SimpleNamespace(
        cfg=m.cfg, pdf=m.pdf, silent=m.silent, start=0, arcs=arcs,
        weights=arcs[:, 2].view("f"), offsets=np.r_[0, 2*n:4*n+1:2].astype("i"),
        final=np.r_[0., np.full(n, np.inf)].astype("f"),
        words={int(i): str(i) for i in np.unique(m.phone)},
    )


def decode(m, scores, lattice=False):
    d = Decoder(m, lattice=lattice)
    for row in scores:
        d.step(row)
    if not np.isfinite(d.final_costs()).any():
        raise ValueError("no completed path")
    print(d.best(True)[0])
    return d


def measure(path, pcm):
    m = Model(path)
    print(path, len(m.final), len(m.arcs), len(m.pdf)-1, m.manifest["pdfs"],
          m.phone.max(), len(m.words))
    scores = m.acoustic_scores(pcm) * float(m.cfg["acoustic-scale"])
    return m, scores


def check_topology():
    r = Reader(SMALL / "am/final.mdl")
    r.token("<TransitionModel>")
    r.token("<Topology>")
    phones, mapping = r.ints(), r.ints()
    assert len(phones) == 202 and all(mapping[p] == 0 for p in phones)
    assert [r.number() for _ in range(6)] == [-1, 1, 2, 0, 1, 2]
    for dest in (0, 1):
        assert r.number() == dest and r.number("f") == 0.5
    assert [r.number() for _ in range(3)] == [-1, -1, 0]
    r.token("</Topology>")


def small_test(pcm):
    check_topology()
    m, scores = measure(SMALL, pcm)
    ru, other = measure(RU, pcm)
    np.testing.assert_array_equal(m.pdf, ru.pdf)
    np.testing.assert_array_equal(m.phone, ru.phone)
    decode(m, scores)
    decode(phone_loop(m), scores)
    with TemporaryDirectory() as tmp:
        corpus = Path(tmp) / "text"
        corpus.write_text("родион потапыч высчитывал каждой новой вершок углубления и давно определил про себя\n" * 50,
                          encoding="utf8")
        dst = Path(tmp) / "adapted"
        adapt(SMALL, corpus, dst, 0.1)
        changed = [p.relative_to(SMALL) for p in SMALL.rglob("*") if p.is_file()
                   and checksum(p) != checksum(dst / p.relative_to(SMALL))]
        assert changed == [Path("graph/Gr.fst")]
        new = Model(dst)
        print("G states", len(m.lm[-1]), len(new.lm[-1]))
        decode(new, scores)
        print("adapted graph with russian scores")
        decode(new, other)
        del new  # Release HCLr memory mapping before Windows removes the copy.
    with np.load(RU / "weights.npz") as data:
        for key, value in data.items():
            component, name = key.split("/")
            np.testing.assert_array_equal(value, m.comps[component][name])
        print("matching arrays", len(data.files))
    missing = set(ru.words.values())
    with (BIG / "graph/phones/align_lexicon.txt").open(encoding="utf8") as f:
        for count, line in enumerate(f, 1):
            missing.discard(line.split()[0])
    print("alignment entries, missing symbols", count, len(missing))
    print("score difference", np.max(np.abs(scores-other)), "words equal", m.words == ru.words)
    decode(ru, other)
    print("small graph with russian scores")
    decode(m, other)
    decode(phone_loop(ru), other)


def big_test(pcm):
    m, scores = measure(BIG, pcm)
    with np.load(RU / "transition.npz") as tr:
        print("big vs russian", {k: np.array_equal(tr[k], getattr(m, k))
                                 for k in ("pdf", "phone")})
    print("same boundaries", checksum(BIG / "graph/phones/word_boundary.int")
          == checksum(SMALL / "graph/phones/word_boundary.int"))
    d = decode(m, scores, True)
    old = Baseline(BIG / "rescore/G.fst")
    candidates = [(c, w) for c, w in d.nbest(10) if np.isfinite(old.cost(w))]
    print("accepted", len(candidates))
    if len(candidates) < 2:
        raise ValueError("need two hypotheses")
    target = candidates[1][1]
    # Add-one bigram trained on 100 repeats of a competing hypothesis.
    counts = Counter(zip((0, *target), (*target, -1)))
    totals = Counter((0, *target))

    def cost(words):
        return sum(math.log((len(m.words)+1+100*totals[a]) / (1+100*counts[a,b]))
                   for a,b in zip((0, *words), (*words, -1)))

    ranked = [(c + cost(w) - old.cost(w), w) for c,w in candidates]
    for c,w in ranked[:2]:
        print(round(c, 3), " ".join(m.words[i] for i in w))
    print("target wins", min(ranked)[1] == target)


if __name__ == "__main__":
    audio, rate = sf.read(BIG / "decoder-test.wav")
    pcm = np.clip(np.rint(resample_poly(audio, 16000, rate)*32768), -32768, 32767).astype("i2")
    with threadpool_limits(1):
        small_test(pcm)
        big_test(pcm)
