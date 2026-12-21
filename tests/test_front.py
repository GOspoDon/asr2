import unittest

import numpy as np
from ruasr2 import MFCC


class Front(unittest.TestCase):
    def test_width(self):
        x = np.arange(16000, dtype="f")
        a = MFCC(23, 13, 20, -400)(x)
        self.assertEqual(a.shape, (98, 13))
        np.testing.assert_allclose(a, MFCC(23, 23)(x)[:, :13], rtol=1e-6, atol=1e-5)
        with self.assertRaises(ValueError):
            MFCC(20, 40)
