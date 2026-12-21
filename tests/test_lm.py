import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from training.lm import adapt, checksum
from ruasr2.openfst import ngram, match


class Adaptation(unittest.TestCase):
    @unittest.skipUnless(os.getenv("ASR2_SMALL"), "requires original split graph")
    def test_graph(self):
        src = Path(os.environ["ASR2_SMALL"])
        original = checksum(src / "graph/Gr.fst")
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "adapted"
            corpus = Path(tmp) / "domain.txt"
            corpus.write_text(
                "речевое распознавание\nраспознавание речи\n", encoding="utf8"
            )
            adapt(src, corpus, dst)
            self.assertEqual(original, checksum(src / "graph/Gr.fst"))
            self.assertNotEqual(original, checksum(dst / "graph/Gr.fst"))
            self.assertEqual(
                checksum(src / "am/final.mdl"), checksum(dst / "am/final.mdl")
            )
            start, words, lm = ngram(dst / "graph/Gr.fst")
            ids = {w: i for i, w in words.items()}
            state, _ = match(lm, start, ids["распознавание"])
            _, cost = match(lm, state, ids["речи"])
            _, base = match(lm, 0, ids["речи"])
            self.assertLess(cost, base)
            self.assertTrue(np.isfinite(lm[-1]).all())
