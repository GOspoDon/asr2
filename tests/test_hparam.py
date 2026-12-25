import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from ruasr2.frontend import delta_desc, frontend_id, input_dim, parse_frontend
from ruasr2.nnet import eval_desc, parse_desc
from ruasr2.package import validate
from ruasr2.runtime import MFCC
from training.hparam_study import ITER1, ITER2, _source_key, slice_corpus, write_configs
from training.torch_tdnnf import make_tdnnf_blocks, resolve_profile


def _write_wav(path: Path, seconds: float = 0.8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(16000 * seconds)
    t = np.arange(n) / 16000.0
    pcm = (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    sf.write(path, pcm, 16000)


class TestFrontendAndBlocks(unittest.TestCase):
    def test_frontend_ids_and_dims(self) -> None:
        self.assertEqual(parse_frontend(frontend_id(40, 2)), (40, 2))
        self.assertEqual(frontend_id(40, 2), "pcm16-16000-mfcc40-25ms-10ms-povey-v1")
        self.assertEqual(parse_frontend(frontend_id(13, 2)), (13, 2))
        self.assertEqual(input_dim(13, 2), 39)
        self.assertEqual(input_dim(26, 2), 78)
        self.assertEqual(input_dim(40, 1), 80)
        self.assertEqual(input_dim(40, 0), 40)
        self.assertEqual(delta_desc(0), "input")
        self.assertIn("Append(input", delta_desc(1))
        self.assertEqual(MFCC(13)(np.zeros(720, "f")).shape, (3, 13))
        self.assertEqual(MFCC(26)(np.zeros(720, "f")).shape, (3, 26))

    def test_delta_descriptors_on_raw_mfcc(self) -> None:
        x = np.arange(20, dtype="f").reshape(5, 4)
        cache = {"input": x}
        for order, dim in ((0, 4), (1, 8), (2, 12)):
            out = eval_desc(parse_desc(delta_desc(order)), {}, {}, cache, 5)
            self.assertEqual(out.shape, (5, dim))

    def test_screening_profiles(self) -> None:
        self.assertEqual(len(ITER1), 10)
        self.assertEqual(len(ITER2), 4)
        self.assertEqual(len(make_tdnnf_blocks(6, "large")), 6)
        self.assertEqual(len(make_tdnnf_blocks(12, "large")), 12)
        causal = resolve_profile(
            {
                "profile": "large",
                "width": 256,
                "rank": 64,
                "prefinal_dim": 96,
                "blocks": [[list(a), list(b)] for a, b in make_tdnnf_blocks(10, "causal")],
            }
        )
        self.assertEqual(causal.right_context, 5)
        feat = resolve_profile(
            {"profile": "large", "width": 256, "rank": 64, "num_ceps": 13, "delta_order": 2}
        )
        self.assertEqual(feat.feat_dim, 39)
        self.assertEqual(feat.num_ceps, 13)

    def test_legacy_bundle_still_validates(self) -> None:
        manifest = Path("models/custom250h/manifest.json")
        if not manifest.is_file():
            self.skipTest("нет models/custom250h")
        self.assertEqual(
            validate("models/custom250h")["frontend"],
            "pcm16-16000-mfcc40-25ms-10ms-povey-v1",
        )


class TestSliceAndConfigs(unittest.TestCase):
    def test_source_key_from_corpus_ids(self) -> None:
        self.assertEqual(_source_key("train_sova_rudevices_0000123"), "sova_rudevices")
        self.assertEqual(_source_key("dev_golos_crowd_0000007"), "golos_crowd")

    def test_slice_corpus_and_write_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "corpus_250h"
            train = src / "train"
            dev = src / "dev_all"
            train.mkdir(parents=True)
            dev.mkdir(parents=True)
            train_wav, train_txt = [], []
            for i, source in enumerate(
                ["sova_rudevices"] * 4 + ["rulibrispeech"] * 4
            ):
                utt = f"train_{source}_{i:07d}"
                wav = src / "audio" / f"{utt}.wav"
                _write_wav(wav, 0.7)
                train_wav.append(f"{utt} {wav}")
                train_txt.append(f"{utt} проверка {source} номер {i}")
            (train / "wav.scp").write_text("\n".join(train_wav) + "\n", encoding="utf8")
            (train / "text").write_text("\n".join(train_txt) + "\n", encoding="utf8")
            dev_wav, dev_txt = [], []
            for i, source in enumerate(["sova_rudevices"] * 3 + ["rulibrispeech"] * 3):
                utt = f"dev_{source}_{i:07d}"
                wav = src / "audio" / f"{utt}.wav"
                _write_wav(wav, 0.7)
                dev_wav.append(f"{utt} {wav}")
                dev_txt.append(f"{utt} отдельная фраза {source} {i}")
            (dev / "wav.scp").write_text("\n".join(dev_wav) + "\n", encoding="utf8")
            (dev / "text").write_text("\n".join(dev_txt) + "\n", encoding="utf8")

            out = root / "corpus_hparam_5h"
            summary = slice_corpus(src, out, train_hours=0.0012, dev_minutes=0.04, seed=42)
            self.assertGreaterEqual(summary["train"]["utterances"], 2)
            self.assertGreaterEqual(summary["dev"]["utterances"], 2)
            self.assertEqual(
                set(summary["train"]["sources"]),
                {"sova_rudevices", "rulibrispeech"},
            )
            self.assertTrue((out / "train" / "wav.scp").is_file())
            self.assertTrue((out / "dev" / "text").is_file())

        paths = write_configs()
        self.assertEqual(len(paths), 15)
        base = json.loads((Path("training/configs/hparam/iter1_base.json")).read_text())
        self.assertEqual(base["model"]["width"], 256)
        self.assertEqual(base["model"]["rank"], 64)
        self.assertEqual(base["decoder"]["beam"], 14.0)
        self.assertEqual(base["decoder"]["lm_scale"], 1.0)
        self.assertEqual(base["decoder"]["word_cost"], 0.0)
        rank32 = json.loads((Path("training/configs/hparam/iter1_rank32.json")).read_text())
        self.assertEqual(rank32["model"]["rank"], 32)
        layers6 = json.loads((Path("training/configs/hparam/iter1_layers6.json")).read_text())
        self.assertEqual(layers6["model"]["num_blocks"], 6)
        self.assertEqual(len(layers6["model"]["blocks"]), 6)
        feat = json.loads((Path("training/configs/hparam/iter2_feat_40_40.json")).read_text())
        self.assertEqual(feat["frontend"]["delta_order"], 0)
        self.assertEqual(feat["model"]["num_ceps"], 40)
        feat13 = json.loads((Path("training/configs/hparam/iter2_feat_13_39.json")).read_text())
        self.assertEqual(feat13["frontend"]["num_ceps"], 13)
        self.assertNotIn("shared_from", feat13.get("hparam", {}))


if __name__ == "__main__":
    unittest.main()
