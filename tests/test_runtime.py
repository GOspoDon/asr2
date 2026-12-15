import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ruasr2.decoder import Decoder, compact
from ruasr2.evaluate import edits
from ruasr2.nnet import eval_desc, parse_desc

from ruasr2 import MFCC


class Tests(unittest.TestCase):
    def test_microphone_callback(self):
        from ruasr2.__main__ import blocks

        audio = bytes(3200)

        class FakeInput:
            def __init__(self, **options):
                self.callback = options["callback"]
                self.active = True

            def __enter__(self):
                self.callback(audio, 1600, None, SimpleNamespace(input_overflow=False))
                return self

            def __exit__(self, *exc):
                self.active = False

        with patch.dict("sys.modules", {"sounddevice": SimpleNamespace(RawInputStream=FakeInput)}):
            source = blocks(SimpleNamespace(cmd="live", device=None))
            self.assertEqual(next(source), audio)
            source.close()

    def test_features(self):
        front = MFCC()
        f = front(np.zeros(720, "f"))
        self.assertEqual(f.shape, (3, 40))
        self.assertTrue(np.all(np.isfinite(f)))
        np.testing.assert_array_equal(f[0], f[-1])

    def test_desc(self):
        values = np.arange(3, dtype="f")[:, None]
        desc = parse_desc("Sum(Offset(x, -1), Scale(-1, x))")
        actual = eval_desc(desc, {}, {}, {"x": values}, 3)
        np.testing.assert_array_equal(actual[:, 0], [0, -1, -1])

    def test_edits(self):
        self.assertEqual(edits("abc", "axc"), (1, 1, 0, 0))
        self.assertEqual(edits("ab", ""), (2, 0, 2, 0))
        self.assertEqual(edits("", "a"), (1, 0, 0, 1))

    def test_paths(self):
        # Epsilon prefix, competing arcs to one destination, epsilon final.
        arcs = np.int32([[0, 1, 0, 1], [1, 2, 0, 2], [2, 3, 0, 2], [0, 4, 0, 3]])
        model = SimpleNamespace(
            arcs=arcs,
            offsets=np.int32([0, 1, 3, 4, 4]),
            weights=np.float32([0, 1, 0, 0]),
            final=np.float32([np.inf] * 3 + [0]),
            start=0,
            pdf=np.int32([-1, 1, 0]),
            silent=np.array([False, True, False]),
            words={1: "а", 2: "б", 3: "в", 4: "г"},
            cfg={"max-active": 10, "min-active": 0, "beam": 10},
        )
        d = Decoder(model)
        d.step(np.float32([0, 2]))
        self.assertEqual(d.best(True), ("а б г", 1))
        compact(d.history, d.links[: d.n])
        self.assertEqual(d.best(True), ("а б г", 1))
        d.reset()
        d.step(np.float32([4, 0]))
        self.assertEqual(d.best(True), ("а в г", 0))
        d.step(np.float32([0, 0]))
        self.assertEqual(d.best(True), ("", 0))
