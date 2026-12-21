import unittest

from training.profiles import PROFILES, network


class Profiles(unittest.TestCase):
    def test_networks(self):
        for name, dims in zip(
            ("smoke", "compact", "medium", "kaldi_chain_1d"),
            [(128, 32, 0), (640, 128, 40), (1024, 128, 100), (1536, 160, 100)],
        ):
            h, b, v = dims
            lines = network(PROFILES[name], 1234)
            self.assertIn("input dim=40 name=input", lines)
            self.assertEqual(f"input dim={v} name=ivector" in lines, bool(v))
            blocks = [x for x in lines if x.startswith("tdnnf-layer")]
            self.assertEqual(
                [int(x.split("time-stride=")[1][0]) for x in blocks],
                [1, 1, 1, 0] + [3] * 12 if v else [1, 3],
            )
            self.assertTrue(all(f"dim={h} bottleneck-dim={b} " in x for x in blocks))
            self.assertEqual(
                [x.split()[1] for x in lines if "dim=1234 " in x],
                ["name=output", "name=output-xent"],
            )
        with self.assertRaises(ValueError):
            network(PROFILES["compact"], 0)
