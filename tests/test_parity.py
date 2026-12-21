import unittest

from scripts.parity import compare


class Metrics(unittest.TestCase):
    def test_difference(self):
        result = compare([3, 4], [0, 4])
        self.assertAlmostEqual(result["cosine"], 0.8)
        self.assertEqual(result["relative"], 0.75)
        self.assertEqual(result["mean_abs"], 1.5)
        self.assertFalse(result["passed"])
        self.assertTrue(compare([0], [0])["passed"])
        for bad in ([float("nan")], [1, 2], []):
            with self.assertRaises(ValueError):
                compare(bad, [1])
