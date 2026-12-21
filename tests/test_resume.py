import json
from pathlib import Path
import tempfile
import unittest
from argparse import Namespace

import numpy as np
import soundfile as sf

from training.__main__ import run


class Resume(unittest.TestCase):
    def test_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = Namespace(
                command="prepare",
                run=root / "run",
                manifest=root / "data.jsonl",
                profile="smoke",
                gpu="no",
                source=None,
                extra=None,
                epochs=None,
                dry_run=False,
                stage=0,
                stop_stage=0,
            )
            sf.write(root / "a.wav", 0.3 * np.sin(np.arange(16000)), 16000)
            args.manifest.write_text(
                json.dumps(dict(audio="a.wav", text="тест", speaker="s"))
            )
            run(args)
            args.command = "resume"
            run(args)
            (args.run / "lm.txt").write_text("different")
            with self.assertRaisesRegex(ValueError, "outputs changed"):
                run(args)
            args.manifest.write_text("")
            with self.assertRaisesRegex(ValueError, "inputs or profile"):
                run(args)
