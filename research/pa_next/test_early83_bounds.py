import unittest

import numpy as np

from early83_bounds import bounds


class Envelope(unittest.TestCase):
    def make(self, d):
        data = np.array(
            [
                [t, 100, 120, 80, 99, v]
                for t, v in [(900, 1), (1800, 1), (2700, 0), (3600, 1)]
            ]
        )
        data[-2:, 2:4] = [300, 1]
        fees = np.array(
            [
                [t, -d * v]
                for t, v in [(900, 0.1), (1800, 0.01), (2700, -0.02), (3600, 0.3)]
            ]
        )
        r = {
            "start": 900,
            "end": 3600,
            "side": d,
            "fill": 100,
            "u": 2,
            "net": 0,
            "gross": 0,
            "funding": 0,
        }
        return r, (data, fees)

    def test_bounds_on_both_sides(self):
        for d in [1, -1]:
            row, data = self.make(d)
            cap = bounds(row, data)
            self.assertEqual(cap["price"], 40)
            self.assertEqual(cap["best"], 100 + 20 * d)
            self.assertAlmostEqual(cap["carry"], 2.4)
            self.assertAlmostEqual(cap["bound"], 42.4)

    def test_flat(self):
        row, (a, f) = self.make(1)
        a[:, 1:5] = 100
        self.assertEqual(bounds(row, (a, f[:0]))["bound"], 0)

    def test_worse_only(self):
        row, (a, f) = self.make(-1)
        a[:, 3] = 100
        self.assertEqual(bounds(row, (a, f[:0]))["bound"], 0)
