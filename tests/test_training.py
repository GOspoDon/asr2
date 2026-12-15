import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
from ruasr2.evaluate import evaluate
from ruasr2.network import Network
from ruasr2.objective import (
    anchored_labels,
    cross_entropy,
    forward_backward,
    lf_mmi,
    phone_loop,
    transcript,
    viterbi,
)

from ruasr2 import Model, Stream, train


class Math(unittest.TestCase):
    def test_alignment(self):
        x = np.zeros(4800, dtype=np.int16)
        x[1440:3360] = 1000
        scores = np.zeros((10, 3))
        lex = {"word": [[1, 2]]}
        seed = anchored_labels(scores, x, ["word"], lex, 1.5, False)
        self.assertEqual(list(seed[[0, -1]]), [0, 0])
        self.assertEqual(set(seed), {0, 1, 2})
        scores[3:6, 1] = 12
        scores[6, 2] = 12
        new = anchored_labels(scores, x, ["word"], lex, 1.5, True)
        self.assertEqual(list(new[3:7]), [1, 1, 1, 2])
        with self.assertRaises(ValueError):
            viterbi(scores[:1], transcript(["word"], lex, 3))

    def test_frozen_batchnorm(self):
        rng = np.random.default_rng(42)
        model = Network({"width": 6, "rank": 2, "strides": [1, 2]}, 3, 42)
        x = rng.normal(size=(17, 40)) * 50
        model.forward(x, update=True)
        stats = {k: v.copy() for k, v in model.stats.items()}
        num = transcript(["w"], {"w": [[1, 2]]}, 3)
        den = phone_loop(3)
        scores, tape = model.forward(x, update=True, frozen=True)
        _, dy = lf_mmi(scores, num, den)
        grad = model.backward(tape, dy)
        for key, p in model.params.items():
            saved = p.copy()
            direction = rng.normal(size=p.shape)
            p[:] = saved + 1e-6 * direction
            plus = lf_mmi(model.forward(x, frozen=True)[0], num, den)[0]
            p[:] = saved - 1e-6 * direction
            minus = lf_mmi(model.forward(x, frozen=True)[0], num, den)[0]
            p[:] = saved
            self.assertAlmostEqual(
                (plus - minus) / 2e-6, np.sum(direction * grad[key]), places=5
            )
        for k, v in stats.items():
            np.testing.assert_array_equal(v, model.stats[k])

    def test_bigram_and_variants(self):
        from ruasr2.graph import bigram, lexicon

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            sentences = [["дом", "кот"], ["кот"]]
            custom = path / "words"
            custom.write_text("дом d o m\nдом d a m\n", encoding="utf8")
            _, lex = lexicon(sentences, custom)
            self.assertEqual(len(lex["дом"]), 2)
            uni, rows, backoff = bigram(sentences, path / "lm.arpa")
            for h, row in rows.items():
                mass = sum(row.get(w, backoff[h] * p) for w, p in uni.items())
                self.assertAlmostEqual(mass, 1)

    def test_graph(self):
        scores = np.random.default_rng(42).normal(size=(3, 3))
        num = transcript(["a"], {"a": [[1], [1, 2]]}, 3)
        den = phone_loop(3)
        for g in (num, den):
            total = 0.0
            best = -1.0
            occ = np.zeros_like(scores)
            for i, j in itertools.product(range(len(g.src)), repeat=2):
                if g.dst[i] != g.src[j]:
                    continue
                path = [g.src[i], g.dst[i], g.dst[j]]
                idx = np.arange(3), g.pdf[path]
                value = np.exp(
                    g.initial[path[0]]
                    + g.final[path[-1]]
                    + g.weights[i]
                    + g.weights[j]
                    + scores[idx].sum()
                )
                total += value
                if value > best:
                    best = value
                    labels = g.pdf[path]
                occ[idx] += value
            z, post = forward_backward(scores, g)
            self.assertAlmostEqual(z, np.log(total))
            np.testing.assert_allclose(post, occ / total, atol=1e-12)
            np.testing.assert_array_equal(viterbi(scores, g)[0], labels)

    def test_sparse_forward_backward_parity(self):
        from ruasr2.objective import forward_backward_reference, context_loop
        rng = np.random.default_rng(2020)
        lex = {"a": [[1, 2]], "b": [[2, 1]]}
        tree = {"roots": [{"pdf": 0},
                          {"side": 0, "group": [-1], "yes": {"pdf": 1},
                           "no": {"pdf": 3}}, {"pdf": 2}], "pdf_count": 4}
        graphs = [phone_loop(3), transcript(["a", "b"], lex, 3),
                  context_loop(lex, 3, tree),
                  transcript(["a", "b"], lex, 3, tree=tree)]
        for g in graphs:
            for frames in (5, 37, 150):
                for scale in (1, 100):
                    scores = rng.normal(size=(frames, int(g.pdf.max()) + 1)) * scale
                    z, post = forward_backward(scores, g)
                    ref, expected = forward_backward_reference(scores, g)
                    np.testing.assert_allclose(z, ref, rtol=1e-12, atol=1e-10)
                    np.testing.assert_allclose(post, expected, rtol=1e-9, atol=1e-10)
                    np.testing.assert_allclose(post.sum(axis=1), 1, atol=1e-9)

    def test_factored_context_bigram(self):
        from ruasr2.objective import context_loop, estimate_phone_bigram, forward_backward_reference
        from ruasr2.context import fit_tree

        lex = {"a": [[1, 2, 1], [1]], "b": [[2, 2, 1]], "c": [[1, 2, 2]]}
        lm = estimate_phone_bigram([["a", "b"], ["c"]], lex, 3)
        tree = fit_tree({}, 3)
        den = context_loop(lex, 3, tree, lm)
        num = transcript(["a", "b"], lex, 3, lm, tree)
        scores = np.random.default_rng(42).normal(size=(30, 3))
        for scale in (1, 100):
            z, post = forward_backward(scores * scale, den)
            ref, expected = forward_backward_reference(scores * scale, den)
            np.testing.assert_allclose(z, ref, atol=1e-10)
            np.testing.assert_allclose(post, expected, atol=1e-10)
            self.assertGreaterEqual(z + 1e-10, forward_backward(scores * scale, num)[0])

    def test_phone_bigram_objective(self):
        from ruasr2.objective import estimate_phone_bigram

        lex = {"a": [[1, 2]], "b": [[2, 1]]}
        lm = estimate_phone_bigram([["a", "b"], ["a"]], lex, 3)
        first, trans = lm
        self.assertAlmostEqual(first.sum(), 1)
        np.testing.assert_allclose(trans.sum(axis=1), 1)
        self.assertTrue(np.all(trans > 0))
        num = transcript(["a"], lex, 3, lm)
        den = phone_loop(3, lm)
        scores = np.random.default_rng(42).normal(size=(4, 3))
        for g in (num, den):
            total = 0.0
            occ = np.zeros_like(scores)
            for edges in itertools.product(range(len(g.src)), repeat=3):
                if any(g.dst[a] != g.src[b] for a, b in zip(edges, edges[1:])):
                    continue
                states = [g.src[edges[0]]] + [g.dst[a] for a in edges]
                idx = np.arange(4), g.pdf[states]
                weight = np.exp(g.initial[states[0]] + g.final[states[-1]]
                                + g.weights[list(edges)].sum() + scores[idx].sum())
                total += weight
                occ[idx] += weight
            z, post = forward_backward(scores, g)
            self.assertAlmostEqual(z, np.log(total))
            np.testing.assert_allclose(post, occ / total, atol=1e-12)
        loss, grad = lf_mmi(scores, num, den)
        self.assertGreaterEqual(loss, 0)
        for t, p in np.ndindex(scores.shape):
            delta = np.zeros_like(scores)
            delta[t, p] = 1e-6
            numerical = (lf_mmi(scores + delta, num, den)[0]
                         - lf_mmi(scores - delta, num, den)[0]) / 2e-6
            self.assertAlmostEqual(numerical, grad[t, p], places=7)

    def test_gradients(self):
        rng = np.random.default_rng(5)
        model = Network({"width": 4, "rank": 2, "strides": [1, 2]}, 3, 5)
        x = rng.normal(size=(13, 40)) * 50
        num = transcript(["a"], {"a": [[1, 2]]}, 3)
        den = phone_loop(3)
        for objective in (
            lambda s: cross_entropy(s, [0, 1, 1, 2, 0]),
            lambda s: lf_mmi(s, num, den),
        ):
            scores, cache = model.forward(x)
            grad = model.backward(cache, objective(scores)[1])
            for k, param in model.params.items():
                direction = rng.normal(size=param.shape)
                original = param.copy()
                eps = 1e-6
                param[:] = original + eps * direction
                plus = objective(model.forward(x)[0])[0]
                param[:] = original - eps * direction
                minus = objective(model.forward(x)[0])[0]
                param[:] = original
                self.assertAlmostEqual(
                    (plus - minus) / (2 * eps),
                    (grad[k] * direction).sum(),
                    places=5,
                    msg=k,
                )
        cfg = {"optimizer": "sgd", "clip_norm": 5.0}
        losses = []
        for i in range(50):
            s, cache = model.forward(x)
            loss, dy = cross_entropy(s, [0, 1, 1, 2, 0])
            losses.append(loss)
            train.update(model, model.backward(cache, dy), {}, i + 1, 0.05, cfg)
        self.assertLess(losses[-1], losses[0] * 0.5)
        print("CE", losses[0], losses[-1])


def fixture(root):
    cfg = json.loads((Path(__file__).resolve().parents[1] / "train.json").read_text())
    cfg.update(
        data=".",
        run="full",
        network={"width": 16, "rank": 4, "strides": [1]},
        batch_size=2,
        checkpoint_batches=1,
    )
    cfg["schedule"] = [
        {"objective": "ce", "epochs": 25, "lr": 0.01},
        {"objective": "lf_mmi", "epochs": 3, "lr": 0.002},
    ]
    (root / "train.json").write_text(json.dumps(cfg))
    for k in range(4):
        t = np.arange(1440) / 16000
        pattern = [0, 220, 440, 880, 0] if k % 2 else [0, 1500, 440, 3100, 0]
        wave = np.concatenate([0.4 * np.sin(2 * np.pi * f * t) for f in pattern])
        sf.write(root / f"{k}.wav", wave, 16000)
    for name, pair in [
        ("wav.scp", None),
        ("text", ["дом", "кот"]),
        ("utt2spk", ["a", "b"]),
        ("phones", ["d o m", "k o t"]),
    ]:
        (root / name).write_text(
            "".join(
                f"{i} " + (pair[i % 2] if pair else f"{i}.wav") + "\n" for i in range(4)
            ),
            encoding="utf8",
        )
    return cfg


class Pipeline(unittest.TestCase):
    def test_word_costs(self):
        from ruasr2.graph import bigram, export

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            net = Network({"width": 4, "rank": 2, "strides": [1]}, 2, 42)
            sentences = [["a"]]
            _, p, _ = bigram(sentences, path / "test.arpa")
            export(
                path,
                net,
                ["sil", "a"],
                {"a": [[1]]},
                sentences,
                {"lm_scale": 2.0, "beam": 10, "max_active": 100, "word_cost": 0.4},
            )
            m = Model(path)
            costs = []

            def visit(state, tids, words, cost):
                if tids == [3, 4] and words == [1]:
                    costs.append(cost + m.final[state])
                for j in range(m.offsets[state], m.offsets[state + 1]):
                    tid, w, _, dst = m.arcs[j]
                    seq = tids + ([tid] if tid else [])
                    if seq == [3, 4][: len(seq)]:
                        visit(
                            dst,
                            seq,
                            words + ([w] if w else []),
                            cost + float(m.weights[j]),
                        )

            visit(m.start, [], [], 0.0)
            expected = 2 * np.log(2) + 0.4 - 2 * np.log(p["<s>"]["a"] * p["a"]["</s>"])
            self.assertAlmostEqual(min(costs), expected, places=5)
            np.testing.assert_array_equal(m.pdf[1:], [0, 0, 1, 1])
            m = None  # Release the memory maps before Windows removes the fixture.

    def test_pruned_prefix_final(self):
        from ruasr2.graph import export
        from ruasr2.runtime import Decoder

        # Each complete word costs more than the beam. At exit, unpaid
        # prefix costs would let unfinished competitors kill every final.
        with tempfile.TemporaryDirectory() as td:
            words = {f"w{i}": [list(seq)] for i, seq in enumerate(
                itertools.product(range(1, 6), repeat=5))}
            net = Network({"width": 4, "rank": 2, "strides": [1]}, 6, 42)
            export(Path(td), net, ["sil", "a", "b", "c", "d", "e"], words,
                   [[w] for w in words],
                   {"lm_scale": 1.5, "beam": 10, "max_active": 3000, "word_cost": 0})
            model = Model(td)
            for word in ("w0", "w781", "w3124"):
                decoder = Decoder(model)
                for phone in words[word][0]:
                    scores = np.full(6, -30, dtype="f")
                    scores[phone] = 0
                    decoder.step(scores)
                self.assertTrue(np.isfinite(model.final[decoder.states[:decoder.n]]).any())
                self.assertEqual(decoder.best(True)[0], word)
            del decoder, model

    def test_shared_prefix_graph_costs(self):
        from ruasr2.graph import bigram, export

        # Prefix words, homophones, alternate pronunciations and backoff.
        sentences = [["a", "b"], ["a", "c"], ["d", "a"], ["b"]]
        lex = {"a": [[1]], "b": [[1, 2], [2]], "c": [[1, 2]], "d": [[2, 1]]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            net = Network({"width": 4, "rank": 2, "strides": [1]}, 3, 42)
            uni, rows, bow = bigram(sentences, path / "reference.arpa")
            export(path, net, ["sil", "a", "b"], lex, sentences,
                   {"lm_scale": 1.7, "beam": 100, "max_active": 10000,
                    "word_cost": 0.3})
            m = Model(path)
            ids = {w: i + 1 for i, w in enumerate(sorted(lex))}

            def prob(h, w):
                return rows[h].get(w, bow[h] * uni[w])

            for words in itertools.product(sorted(lex), repeat=2):
                for variants in itertools.product(*(lex[w] for w in words)):
                    tids = [tid for seq in variants for p in seq
                            for tid in (2*p+1, 2*p+2)]
                    target = [ids[w] for w in words]
                    best = np.inf
                    stack = [(m.start, 0, 0, 0.0)]
                    while stack:
                        s, t, k, cost = stack.pop()
                        if t == len(tids) and k == len(target):
                            best = min(best, cost + m.final[s])
                        for j in range(m.offsets[s], m.offsets[s+1]):
                            tid, w, _, dst = m.arcs[j]
                            if tid and (t == len(tids) or tid != tids[t]):
                                continue
                            if w and (k == len(target) or w != target[k]):
                                continue
                            stack.append((dst, t + bool(tid), k + bool(w),
                                          cost + float(m.weights[j])))
                    expected = len(tids)*np.log(2) + 0.6
                    expected += sum(np.log(len(lex[w])) for w in words)
                    expected -= 1.7 * sum(np.log(prob(h, w)) for h, w in
                                          zip(("<s>",) + words, words + ("</s>",)))
                    self.assertAlmostEqual(best, expected, places=5)
            del m

    def test_resume_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = fixture(root)
            path = root / "train.json"
            full = train.train(path)
            cfg["run"] = "split"
            path.write_text(json.dumps(cfg))
            real = train.save

            def stop(*args):
                real(*args)
                if args[-1] == 3:
                    raise InterruptedError

            with patch.object(train, "save", stop), self.assertRaises(InterruptedError):
                train.train(path)
            result = train.train(path, True)
            with (
                np.load(full / "weights.npz") as a,
                np.load(result / "weights.npz") as b,
            ):
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
            model = Model(result)
            evaluate(model, root, root / "report.json", loop=True)
            rows = json.loads((root / "report.json").read_text(encoding="utf8"))
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(row["hyp"], row["ref"])
                self.assertEqual(
                    row["phones"],
                    ["d", "o", "m"] if row["ref"] == "дом" else ["k", "o", "t"],
                )
            x = train.audio(root / "0.wav")
            stream = Stream(model, False)
            features = model.front(x.astype("f"))
            net = Network(cfg["network"], len(model.pdf[1::2]), cfg["seed"])
            with np.load(result / "weights.npz") as data:
                net.load(data)
            scores = model.acoustic_scores(x)
            np.testing.assert_allclose(
                net.forward(features, frozen=True)[0], scores, atol=2e-5
            )
            frames = []
            advance = stream.decoder.step

            def record(frame, *args):
                if frame.size:
                    frames.append(frame)
                advance(frame, *args)

            with patch.object(stream.decoder, "step", record):
                for chunk in np.array_split(x, 37):
                    stream.accept(chunk)
                stream.flush()
                np.testing.assert_allclose(frames, scores, atol=2e-5)
            advance = None
            stream.accept(x)
            base = stream.flush()
            for chunk in np.array_split(x, 37):
                stream.accept(chunk)
            self.assertEqual(stream.flush(), base)
            del stream, model
            self.assertTrue(base)
            cfg["seed"] += 1
            path.write_text(json.dumps(cfg))
            with self.assertRaises(ValueError):
                train.train(path, True)
            cfg.update(run="continued", initial_model="split/model")
            cfg["schedule"] = [{"objective": "lf_mmi", "epochs": 1, "lr": 0.001}]
            path.write_text(json.dumps(cfg))
            Model(train.train(path))
            meta = result / "manifest.json"
            data = json.loads(meta.read_text())
            data["version"] += 1
            meta.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                Model(result)


    def test_context_pipeline(self):
        from ruasr2.context import pdf_parents

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = fixture(root)
            path = root / "train.json"
            # Explicit shared central phone in distinct left/right contexts.
            (root / "context.lex").write_text("дом d o m\nкот k o t\n", encoding="utf8")
            cfg["lexicon"] = "context.lex"
            # Make the shared vowel acoustically distinct across contexts.
            t = np.arange(1440) / 16000
            for k in range(4):
                pattern = [0, 220, 660, 880, 0] if k % 2 else [0, 1500, 440, 3100, 0]
                wave = np.concatenate([0.4 * np.sin(2 * np.pi * f * t) for f in pattern])
                sf.write(root / f"{k}.wav", wave, 16000)
            cfg["schedule"] = [{"objective": "ce", "epochs": 4, "lr": 0.01}]
            path.write_text(json.dumps(cfg))
            mono = train.train(path)
            cfg.update(run="context", initial_model="full/model", export_stages=True,
                       context={"max_pdfs": 12, "min_frames": 1},
                       phone_lm="bigram")
            cfg["schedule"] = [
                {"objective": "ce", "epochs": 2, "lr": 0.001, "freeze_bn": True},
                {"objective": "lf_mmi", "epochs": 2, "lr": 0.001, "freeze_bn": True},
            ]
            path.write_text(json.dumps(cfg))
            result = train.train(path)
            tree = json.loads((result / "tree.json").read_text())
            parents = pdf_parents(tree)
            self.assertGreaterEqual(len(parents), len(tree["roots"]))
            # A positive split is tested independently with controlled statistics;
            # this integration fixture must also support a valid unsplit tree.
            model = Model(result)
            np.testing.assert_array_equal(model.pdf[1:], np.repeat(np.arange(len(parents)), 2))
            x = train.audio(root / "0.wav")
            scores = model.acoustic_scores(x)
            self.assertEqual(scores.shape[1], len(parents))
            self.assertTrue(np.isfinite(scores).all())
            stream = Stream(model, False)
            stream.accept(x)
            expected = stream.flush()
            for chunk in np.array_split(x, 37):
                stream.accept(chunk)
            self.assertEqual(stream.flush(), expected)
            del stream, model
            self.assertEqual(train.train(path, True), result)
            # Independently force a known valid split to exercise the larger head.
            from ruasr2.context import fit_tree
            def split_tree(stats, count, **kwargs):
                tree = fit_tree(stats, count, **kwargs)
                if tree["pdf_count"] == count:
                    p = 1
                    tree["roots"][p] = {"side": 0, "group": [-1],
                                        "yes": {"pdf": p}, "no": {"pdf": count}}
                    tree["pdf_count"] += 1
                return tree
            cfg["run"] = "expanded"
            path.write_text(json.dumps(cfg))
            with patch.object(train, "fit_tree", split_tree):
                expanded = train.train(path)
            model = Model(expanded)
            self.assertGreater(model.manifest["pdfs"], len(tree["roots"]))
            self.assertEqual(model.acoustic_scores(x).shape[1], model.manifest["pdfs"])
            from ruasr2.evaluate import alignment_stats
            evaluate(model, root, root / "context_report.json", loop=True)
            alignment_stats(model, root, root / "context_alignment.json")
            report = json.loads((root / "context_report.json").read_text(encoding="utf8"))
            self.assertEqual(len(report), 4)
            self.assertTrue(all("loop" in row for row in report))
            stats = json.loads((root / "context_alignment.json").read_text(encoding="utf8"))
            self.assertFalse(stats["failed"])
            self.assertEqual(len(stats["occupancy"]), model.manifest["pdfs"])
            del model
            cfg["run"] = "expanded_resume"
            path.write_text(json.dumps(cfg))
            real_save = train.save

            def interrupt(*args):
                real_save(*args)
                if args[-1] in (4, 5):
                    raise InterruptedError

            with patch.object(train, "fit_tree", split_tree):
                with patch.object(train, "save", interrupt), self.assertRaises(InterruptedError):
                    train.train(path)
                with patch.object(train, "fit_tree", side_effect=AssertionError):
                    with patch.object(train, "save", interrupt), self.assertRaises(InterruptedError):
                        train.train(path, True)
                    resumed = train.train(path, True)
            self.assertTrue((resumed.parent / "epoch-2" / "manifest.json").is_file())
            with np.load(expanded / "weights.npz") as a, np.load(resumed / "weights.npz") as b:
                self.assertEqual(set(a.files), set(b.files))
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])
