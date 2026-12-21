import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from ruasr2 import Model, Stream
from ruasr2.decoder import Decoder
from ruasr2.adaptation import Online
from ruasr2.kaldi import read_network
from ruasr2.nnet import eval_node
from ruasr2.openfst import match


class OriginalTests(unittest.TestCase):
    def test_text_am(self):
        text = """<TransitionModel> <Topology> <TopologyEntry>
<ForPhones> 1 </ForPhones> <State> 0 <ForwardPdfClass> 0 <SelfLoopPdfClass> 1
<Transition> 0 0.5 <Transition> 1 0.5 </State> <State> 1 </State>
</TopologyEntry> </Topology> <Tuples> 1 1 0 0 1 </Tuples>
<LogProbs> [ 0 -0.69 -0.69 ] </LogProbs> </TransitionModel>
<Nnet3>
input-node name=input dim=2
component-node name=dense component=a input=input
output-node name=output input=dense objective=linear

<NumComponents> 1 <ComponentName> a <FixedAffineComponent>
<LinearParams> [
 1 2
 3 4 ]
<BiasParams> [ 1 0 ] </FixedAffineComponent> </Nnet3>
<LeftContext> 0 <RightContext> 0 <Priors> [ ]"""
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "final.mdl"
            f.write_text(text)
            pdf, phone, nodes, comps, left, right = read_network(f)
        np.testing.assert_array_equal(pdf, [-1, 1, 0])
        np.testing.assert_array_equal(phone, [0, 1, 1])
        values = eval_node("output", nodes, comps, {"input": np.float32([[2, 1]])}, 1)
        np.testing.assert_array_equal(values, [[5, 10]])

    def test_lattice_recombination(self):
        m = SimpleNamespace(
            arcs=np.int32([[0, 1, 0, 1], [1, 2, 0, 2], [1, 3, 0, 2], [0, 4, 0, 3]]),
            offsets=np.int32([0, 1, 3, 4, 4]),
            weights=np.float32([0, 1, 0, 0]),
            final=np.float32([np.inf] * 3 + [0]),
            start=0,
            pdf=np.int32([-1, 0]),
            silent=np.array([False, False]),
            cfg={"beam": 10, "lattice-beam": 2, "min-active": 0, "max-active": 4},
        )
        dec = Decoder(m, lattice=True)
        dec.step(np.float32([2]))
        self.assertEqual(dec.nbest(), [(0.0, (1, 3, 4)), (1.0, (1, 2, 4))])
        dec.reset()
        self.assertEqual(dec.nbest(), [])

    def test_online_mean_and_posterior(self):
        e = SimpleNamespace(
            window=2,
            global_frames=1,
            mean=np.array([2.0]),
            left=0,
            right=0,
            lda=np.array([[1.0, 0.0]]),
            const=np.zeros(5),
            means=np.zeros((5, 1)),
            inv=np.ones((5, 1)),
            offset=1.0,
            quad=np.ones((5, 1, 1)),
            proj=np.ones((5, 1, 1)),
        )
        online = Online(e)
        first = online.update(np.array([[4.0]]))
        self.assertAlmostEqual(online.buf[-1][1, 0], 1.0)
        self.assertAlmostEqual(float(first[0, 0]), 1.4 / 1.1 - 1, places=6)
        last = online.update(np.array([[6.0], [10.0]]), finish=True)
        self.assertAlmostEqual(online.buf[-1][1, 0], 2.0)
        self.assertAlmostEqual(float(last[0, 0]), 3 / 1.3 - 1, places=6)

    def test_backoff(self):
        lm = (
            np.array([1, 3, 3, 3]),
            np.array([0, 2, 3, 3]),
            np.array([-1, 0, 1]),
            np.array([1, 2, 2]),
            np.array([np.inf, 0.5, 0.75]),
            np.array([1.0, 2.0, 3.0]),
            np.array([-1, 0, 0]),
            np.zeros(3),
        )
        self.assertEqual(match(lm, 1, 1), (2, 1.5))
        self.assertEqual(match(lm, 1, 2), (0, 3.0))
        self.assertEqual(match(lm, 1, 3), (-1, np.inf))

    @unittest.skipUnless(
        os.getenv("ASR2_SMALL"), "set ASR2_SMALL to original model directory"
    )
    def test_original_stream(self):
        with threadpool_limits(1):
            m = Model(os.environ["ASR2_SMALL"])
            self.assertEqual(len(m.pdf), 9855)
            self.assertEqual(len(m.comps), 87)
            x = np.random.default_rng(42).integers(-1000, 1000, 16017, dtype=np.int16)
            ref = m.acoustic_scores(x)
            self.assertTrue(np.isfinite(ref).all())
            stream = Stream(m, endpoint=False)
            for stride in [317, len(x)]:
                scores = []
                step = stream.decoder.step

                def collect(row, start=-1):
                    if start < 0:
                        scores.append(row.copy())
                    step(row, start)

                stream.decoder.step = collect
                for i in range(0, len(x), stride):
                    stream.accept(x[i : i + stride])
                self.assertGreater(np.linalg.norm(stream.online.linear[1:]), 0)
                stream.flush()
                stream.decoder.step = step
                np.testing.assert_allclose(scores, ref, atol=0.001, rtol=0.0001)
            # Weight pushing changes complete paths by one common offset.
            root = m.start % len(m.final)
            shift = m.final[root] - m.search_final[root]
            self.assertAlmostEqual(float(m.weights[0]), np.log(2), places=6)
            self.assertAlmostEqual(
                float(
                    np.exp(-m.lm[5][: m.lm[1][1]].astype("d")).sum()
                    + np.exp(-m.lm[-1][0])
                ),
                1.0,
                places=4,
            )
            self.assertAlmostEqual(float(shift), 0.0, places=4)
            native = Path("models/russian")
            if (native / "transition.npz").exists():
                with np.load(native / "transition.npz") as tr:
                    np.testing.assert_array_equal(tr["pdf"][1:], m.pdf[1:])
                    np.testing.assert_array_equal(tr["phone"][1:], m.phone[1:])
                with np.load(native / "weights.npz") as w:
                    for key in w.files:
                        name, field = key.split("/")
                        np.testing.assert_array_equal(w[key], m.comps[name][field])

                converted = Model(native)
                features = m.front(x.astype("f"))
                vec = Online(m.extractor).update(features, finish=True)

                def layers(model):
                    cache = {"input": features, "ivector": vec}
                    return [
                        eval_node(name, model.nodes, model.comps, cache, len(features))
                        for name in ("delta", "tdnnf4.noop", "output")
                    ]

                for actual, expected in zip(layers(m), layers(converted)):
                    np.testing.assert_allclose(actual, expected, atol=1e-5)
