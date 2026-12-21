from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from ruasr2.kaldi import Reader


class CompressedTests(unittest.TestCase):
    def read(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "matrix"
            path.write_bytes(b"\0B" + data)
            return Reader(path).matrix()

    def test_linear(self):
        for token, payload in [(b"CM2 ", b"\0\0\xff\xff"), (b"CM3 ", b"\0\xff")]:
            data = token + struct.pack("<ffii", -2, 4, 1, 2) + payload
            np.testing.assert_array_equal(self.read(data), [[-2, 2]])
            with self.assertRaises(ValueError):
                self.read(data[:-1])

    def test_column_major(self):
        data = b"CM " + struct.pack("<ffii8H", 0, 65535, 4, 2,
                                     0, 64, 320, 509, 1, 2, 3, 4)
        matrix = self.read(data + bytes([32, 128, 193, 255, 0, 64, 192, 255]))
        np.testing.assert_allclose(matrix, [[32, 1], [192, 2], [323, 3], [509, 4]])

    def test_invalid_dimension(self):
        with self.assertRaises(ValueError):
            self.read(b"CM3 " + struct.pack("<ffii", 0, 1, -2, -2))
        with self.assertRaises(ValueError):
            self.read(b"DP " + struct.pack("<bi", 4, 2**30))
