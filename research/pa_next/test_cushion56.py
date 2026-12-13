"""Cost floor, continuation and disjoint ranking tests."""

import unittest
from types import SimpleNamespace

from cushion_guard import Cushion, barrier
from cushion_panel import manifest, shortlist
from cushion_study import scenarios


def make(policy="cost", d=1, target=None):
    return Cushion(
        "cushion_" + policy,
        SimpleNamespace(end=900, entry=100.0, side=d, partial=target or 100 + 5 * d),
        0.01,
    )


def close(g, m, op=None, left=1.0, sold=False, stop=None):
    t = g.last + 60
    o = op if op is not None else m
    g.bar(t, m, 1)
    g.candle(t, o, max(o, m), min(o, m), m)
    return g.close(
        t + 60,
        m,
        100,
        2.5 if sold else 0,
        152.5 if left == 0.5 else 100,
        0,
        0,
        left,
        sold,
        stop or 100 - 5 * g.side,
    )


class Cases(unittest.TestCase):
    def test_manifest(self):
        manifest()
        self.assertEqual(len(set(scenarios())), 17)

    def test_ranks(self):
        a = [(-i, "a") for i in range(100)]
        b = [(-i, "b") for i in range(50)]
        self.assertEqual(shortlist([a, b]), sorted(a)[24:48])
        self.assertEqual(shortlist([b, b[:20]]), sorted(b)[24:48])

    def test_barrier(self):
        for d in (1, -1):
            for left in (0.5, 1.0):
                for strong in (False, True):
                    level = barrier(100, d, 0.01, 0.1, 0.02, stress=strong, left=left)
                    r = 0.0019 if strong else 0.0014
                    for x, ok in ((level, True), (level - d * 0.01, False)):
                        self.assertEqual(
                            left * (d * (x - 100) - 100 * r - x * (r + 0.0005)) >= 0.12,
                            ok,
                        )

    def test_credit(self):
        self.assertEqual(
            barrier(100, -1, 0.01, -10, 0.12), barrier(100, -1, 0.01, 0, 0.12)
        )
        self.assertIsNone(barrier(100, -1, 0.01, 100, 0))

    def test_invalid(self):
        for d in (0, True, 1.0):
            with self.assertRaises(ValueError):
                barrier(100, d, 0.01, 0, 0)
        with self.assertRaises(ValueError):
            barrier(100, 1, 0.01, 0, -1)
        with self.assertRaises(ValueError):
            make("other")

    def test_half(self):
        for d, val in ((1, 100.34), (-1, 99.67)):
            g = make(d=d)
            self.assertEqual(close(g, 100 + 2.49 * d), 100 - 5 * d)
            self.assertEqual(close(g, 100 + 2.5 * d), val)
            self.assertEqual(g.upgrades[0][0], 1020)

    def test_stress(self):
        for d, val in ((1, 100.44), (-1, 99.57)):
            self.assertEqual(close(make("stress", d), 100 + 2.5 * d), val)

    def test_no_touch_activation(self):
        g = make()
        self.assertEqual(close(g, 102, op=104), 95)
        self.assertFalse(g.upgrades)

    def test_legal_tick(self):
        g = make(target=100.6)
        self.assertEqual(close(g, 100.34), 100.29)
        self.assertFalse(g.upgrades)
        self.assertEqual(close(g, 100.35, stop=100.29), 100.34)

    def test_ratchet(self):
        for d in (1, -1):
            g = make(d=d)
            self.assertEqual(close(g, 100 + 3 * d, stop=100 + d), 100 + d)
            self.assertFalse(g.upgrades)

    def test_confirm(self):
        for d in (1, -1):
            g = make("confirm", d)
            close(g, 100 + 2 * d)
            close(g, 100 + 3 * d, op=100 + 2 * d)
            self.assertFalse(g.confirmed)
            close(g, 100 + 4 * d, op=100 + 3 * d)
            self.assertEqual(g.confirmed, 1080)
            self.assertEqual(len(g.upgrades), 1)

    def test_gap(self):
        g = make("confirm")
        close(g, 102)
        close(g, 103)
        g.bar(g.last + 60, 0, 0)
        close(g, 104, op=103)
        self.assertFalse(g.confirmed)

    def test_failure(self):
        g = make("confirm")
        close(g, 101)
        close(g, 103, op=104)
        close(g, 103.5, op=103)
        self.assertFalse(g.confirmed)

    def test_trim(self):
        g = make("tail")
        close(g, 101)
        close(g, 102)
        close(g, 106, op=105, left=0.5)
        self.assertFalse(g.upgrades)

    def test_sale(self):
        g = make("tail")
        close(g, 101)
        close(g, 102)
        self.assertEqual(close(g, 106, op=105, left=0.5, sold=True), 103.22)
        self.assertEqual(g.upgrades[-1][1], "tail")

    def test_missing_candle(self):
        g = make()
        g.bar(900, 106, 0)
        with self.assertRaises(ValueError):
            g.candle(900, 102, 106, 101, 105)


if __name__ == "__main__":
    unittest.main()
