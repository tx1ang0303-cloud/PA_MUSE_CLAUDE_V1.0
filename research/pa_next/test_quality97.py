import unittest
from dataclasses import replace

import numpy as np

from quality97_model import apply, check, features, fit, month, predict
from quality97_null import draw
from test_lock94 import trade
from trend70_data import day

T = day("2024-07-01")


def sample(i):
    return {
        "pool": "next",
        "t": T - (10 + i) * 86400,
        "end": T - (9 + i) * 86400,
        "m": "crypto",
        "valid": 1,
        "filled": 1,
        "x": [i % 5, i % 3, 1.0],
        "y": [i / 100, 0, 0.0],
    }


class Quality(unittest.TestCase):
    def test_rules(self):
        check()
        self.assertEqual(month(T + 1), T)
        self.assertEqual(month(T - 1), day("2024-06-01"))

    def test_minimum(self):
        rows = [sample(i) for i in range(50)]
        self.assertIsNone(fit(rows[:-1], "crypto", T))
        self.assertEqual(fit(rows, "crypto", T)[0], 50)
        self.assertIsNone(fit(rows, "stock", T))

    def test_heldout_censorship(self):
        rows = [sample(i) for i in range(50)]
        exp = predict([1, 2, 3], fit(rows, "crypto", T))
        for r in [
            {"t": T - 345600},
            {"end": T},
            {"pool": "side23"},
            {"m": "stock"},
            {"filled": 0},
            {"valid": 0},
        ]:
            other = sample(1) | {"y": [99.0, 99.0, 99.0]} | r
            self.assertEqual(predict([1, 2, 3], fit(rows + [other], "crypto", T)), exp)

    def test_future_price(self):
        p = replace(trade("bank").p, initial=T)
        a = np.array(
            [[T + i * 900, 99, 102, 98, 101, 10] for i in range(-208, 2)], float
        )
        f = features(p, a)
        self.assertTrue(f is not None)
        a[-2:, 4] = 5000
        np.testing.assert_array_equal(features(p, a), f)
        a[-3, 5] = 0
        self.assertIsNone(features(p, a))
        self.assertIsNone(features(p, a[1:]))

    def test_application(self):
        p = replace(trade("bank").p, initial=T, t=T)
        r = {
            "n": 55,
            "value": 0,
            "flip": 0.5,
            "safe": -0.1,
            "last_signal": T - 345601,
            "last_end": T - 1,
        }
        self.assertIsNone(apply(p, r, "value"))
        self.assertIsNone(apply(p, r, "flip"))
        self.assertEqual(apply(p, r, "rank"), replace(p, score=2))
        self.assertEqual(apply(p, {"n": 0}, "safe"), p)
        self.assertEqual(apply(replace(p, m="stock"), r, "coin").m, "stock")
        with self.assertRaises(ValueError):
            apply(p, r | {"last_signal": T - 345600}, "rank")

    def test_monthly_shuffle(self):
        buckets = {1: ([1, 2, 3], [1, 3]), 2: ([4, 5], [4]), 3: ([7], [])}
        for i in range(30):
            chosen = draw(buckets, i)
            self.assertEqual(chosen, draw(buckets, i))
            self.assertEqual(len(chosen), 3)
            self.assertEqual(len(chosen & {1, 2, 3}), 2)
            self.assertEqual(len(chosen & {4, 5}), 1)
