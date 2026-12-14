import unittest

import numpy as np

from trend91_data import decode
from trend91_prefix import independent
from trend91_signal import check, choose, gap


class TrendTest(unittest.TestCase):
    def setUp(self):
        a = np.tile(np.array([0, 5, 6, 4, 5, 1.0]), (18, 1))
        a[:, 0] = np.arange(18) * 900
        a[13, 1:5] = [5, 8, 4, 7]
        a[14:16, 1:5] = [7, 8, 6, 7]
        self.a = a
        self.t = 14400

    def test_protocol(self):
        check()

    def test_touches(self):
        self.assertEqual(gap(self.a, self.t, 1), 13500)
        self.assertFalse(gap(self.a, self.t, -1))

    def test_mirror(self):
        a = self.a.copy()
        a[:, 1:5] = 20 - self.a[:, [1, 3, 2, 4]]
        self.assertEqual(gap(a, self.t, -1), 13500)
        a[15, 2] += 0.1
        self.assertFalse(gap(a, self.t, -1))

    def test_retrace(self):
        self.a[15, 3] -= 0.01
        self.assertFalse(gap(self.a, self.t, 1))

    def test_weak_middle(self):
        self.a[13, 4] -= 0.01
        self.assertFalse(gap(self.a, self.t, 1))

    def test_untraded(self):
        for j in range(12, 16):
            a = self.a.copy()
            a[j, 5] = 0
            self.assertFalse(gap(a, self.t, 1))

    def test_prefix(self):
        self.a[16:, 1:5] = 0.1
        self.assertEqual(gap(self.a[:16], self.t, 1), gap(self.a, self.t, 1))
        with self.assertRaises(ValueError):
            gap(self.a[1:], self.t, 1)
        self.a[4, 0] += 1
        with self.assertRaises(ValueError):
            gap(self.a, self.t, 1)

    def test_arms(self):
        for v in [0, 13500]:
            self.assertEqual(choose("route", v), "base" if v else "brake_bank")
            self.assertNotEqual(choose("route", v), choose("reverse", v))
            self.assertEqual(bool(choose("intact", v)), bool(v))
            self.assertEqual(bool(choose("absent", v)), not v)
        with self.assertRaises(ValueError):
            choose("bad", 1)

    def test_random(self):
        rng = np.random.default_rng(91)
        for i in range(200):
            b = self.a.copy()
            b[:, 1:5] = np.sort(rng.integers(1, 20, (18, 4)), axis=1)[:, [1, 3, 0, 2]]
            if i % 2:
                b[:, [1, 4]] = b[:, [4, 1]]
            for d in [1, -1]:
                self.assertEqual(gap(b, self.t, d), independent(b, self.t, d))

    def test_funding(self):
        rates = "".join(
            f"{t + 47},8,-0.00002\n"
            for t in range(1609459200000, 1612137600000, 28800000)
        )
        a, m = decode(rates.encode(), "f", "2021-01")
        self.assertEqual(m, 47)
        self.assertEqual(a[0, 0], 1609459200)
        with self.assertRaises(ValueError):
            decode(rates[:-28].encode(), "f", "2021-01")
        with self.assertRaises(ValueError):
            decode(rates.replace("0047,", "1047,").encode(), "f", "2021-01")
