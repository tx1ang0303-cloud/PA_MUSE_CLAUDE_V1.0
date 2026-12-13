"""Payment chronology, floors, integer exits and counterexamples."""

import unittest
from itertools import product
from math import inf, nextafter
from types import SimpleNamespace

from clock_agree import CASES
from quota_check import available, witness
from quota_stream import Balance, least_pair, manifest, mixed, schedule, size_cap

T = 1741369500


def books():
    z = {c: Balance() for c in CASES}
    for x in z.values():
        x.settle(T, 0.0)
    return z


class TestQuota(unittest.TestCase):
    def test_manifest(self):
        manifest()

    def test_incomplete(self):
        b = books()
        del b[19, 5]
        with self.assertRaises(ValueError):
            mixed(b)

    def test_zero_boundary(self):
        z = Balance()
        z.settle(T, 0.0)
        self.assertEqual(z.floor, 493.75)
        self.assertEqual(z.space(0), 6.25)
        z.settle(T + 60, 0.002)
        self.assertAlmostEqual(z.space(0), 0.001)

    def test_no_unlock_after_loss(self):
        z = Balance()
        z.settle(T, 1)
        z.settle(T + 60, -1.5)
        self.assertAlmostEqual(z.floor, 500.5)
        self.assertEqual(z.space(0), 0)

    def test_sticky_daily_limit(self):
        z = Balance()
        z.settle(T, -4)
        z.settle(T + 60, 3.99)
        self.assertTrue(z.locked)
        self.assertEqual(z.space(0), 0.0)
        z.settle(T + 86400, 0.0)
        self.assertFalse(z.locked)
        self.assertGreater(z.space(0), 0.0)

    def test_bad_cash(self):
        z = Balance()
        z.settle(T, 1.0)
        for t, value in ((-5, 1.0), (T - 1, 0.0), (T + 1, float("nan"))):
            with self.assertRaises(ValueError):
                z.settle(t, value)
        with self.assertRaises(ValueError):
            z.space(-1)

    def test_pending_pressure(self):
        z = Balance()
        z.settle(T, 0.5)
        self.assertEqual(z.space(0.25), 0)
        self.assertAlmostEqual(z.space(0.12), 0.13)

    def test_upward_round_minimum(self):
        p = SimpleNamespace(entry=25.0)
        spec = {"ctVal": "10", "lotSz": "0.2", "minSz": "0.25"}
        qty, v = least_pair(p, spec)
        self.assertEqual(qty, 0.8)
        self.assertAlmostEqual(v, 200.2)

    def test_bad_spec(self):
        for a in ("NaN", "0", "-1"):
            with self.assertRaises(ValueError):
                least_pair(
                    SimpleNamespace(entry=10), {"lotSz": a, "minSz": "1", "ctVal": "1"}
                )

    def test_one_possible_pair(self):
        self.assertAlmostEqual(size_cap("reserve", True, 0.02, 10.0, 12.0, 0.1), 10.0)
        self.assertEqual(size_cap("reserve", True, 0.02, 10.0, 12.0, 0.22), 11.0)

    def test_reserve_never_raises_cap(self):
        for k, b, limit in product(
            ("reserve", "minimum", "full"),
            (False, True),
            (0.0, nextafter(10.0, 0.0), 10.0, nextafter(10.0, inf), 20.0),
        ):
            self.assertLessEqual(size_cap(k, b, 0.02, 10.0, limit, 0.3), limit)

    def test_unknown_mode(self):
        for kind in ("none", "bad"):
            with self.assertRaises(ValueError):
                size_cap(kind, True, 0.02, 10.0, 50.0, 0.3)
        with self.assertRaises(ValueError):
            size_cap("reserve", 1, 0.02, 10.0, 50.0, 0.3)

    def test_before_gain(self):
        self.assertEqual(size_cap("minimum", False, 0.02, 10.0, 44.0, 0.1), 44.0)

    def test_nonbinding_peak(self):
        b = books()
        self.assertFalse(mixed(b))
        for x in b.values():
            x.settle(T + 60, 0.1)
        self.assertFalse(mixed(b))
        for x in b.values():
            x.settle(T + 120, -0.3)
        self.assertFalse(mixed(b))

    def test_mixed_peak(self):
        b = books()
        for (fee, extra), x in b.items():
            x.settle(T + 60, (24 - fee - extra) / 10000)
        self.assertTrue(mixed(b))

    def test_stale(self):
        with self.assertRaises(ValueError):
            schedule(
                T + 1, [SimpleNamespace(end=T + 1)], [], {}, {}, {}, books(), "full"
            )

    def test_unknown_owner(self):
        with self.assertRaises(ValueError):
            schedule(
                T,
                [SimpleNamespace(end=T)],
                [SimpleNamespace(owner="mixed")],
                {},
                {},
                {},
                books(),
                "full",
            )

    def test_counterexample(self):
        history = [(T, (0.20, 100, 50))]
        risk = 0.004
        self.assertTrue(all(available(history, *c, 0)[0] >= risk for c in CASES))
        z = witness(history, 0, risk)
        self.assertTrue(7 < z["fee"] < 19 and 0 < z["extra"] < 5)
        self.assertLess(z["room"], risk)
        self.assertGreater(z["peak"], 500.0)

    def test_dense_unmixed(self):
        for pnl in (-0.2, 1.4):
            path = [(T, (pnl, 100, 0)), (T + 60, (pnl - 0.05, 150, 50))]
            floor = available(path, 19, 5, 0.0)[0]
            for i, j in product(range(49), range(21)):
                self.assertGreaterEqual(
                    available(path, 7 + i / 4, j / 4, 0.0)[0] + 1e-9, floor
                )


if __name__ == "__main__":
    unittest.main()
