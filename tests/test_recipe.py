import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from training.corpus import prepare
from training.__main__ import validate


class CorpusTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "manifest.jsonl"
        x = .3*np.sin(np.arange(8000)*.2)
        sf.write(self.root / "one.flac", np.stack([x,x], axis=1), 8000)
        self.row = dict(audio="one.flac", speaker="а", text="Привет, мир!")

    def build(self, other):
        self.manifest.write_text("\n".join(map(json.dumps, [self.row, other])), encoding="utf8")
        prepare(self.root, self.manifest)

    def test_tables(self):
        self.build(self.row)
        validate(self.root, 0)
        wav = sf.info(next((self.root / "wav").glob("*.wav")))
        self.assertEqual((wav.frames, wav.channels, wav.samplerate), (16000,1,16000))
        self.assertEqual((self.root/"lm.txt").read_text(encoding="utf8"), "привет мир\n")
        self.assertIn("duplicate", (self.root/"rejected.txt").read_text())
        with self.assertRaisesRegex(ValueError, "G.fst"):
            validate(self.root, 1)

    def test_split(self):
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.build(dict(self.row, split="test"))
