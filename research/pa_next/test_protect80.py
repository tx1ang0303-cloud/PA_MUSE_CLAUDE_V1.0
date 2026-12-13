import unittest
from dataclasses import replace

from protect80_trade import Plan, Protect, check, pattern, select
from test_follow73 import P, feed
from trend70_data import START

bars = [
    (100.3, 101, 100.1, 100.8),
    (100.8, 101.4, 100.7, 101.2),
    (101.2, 101.6, 101, 101.45),
    (101.4, 101.5, 100.9, 101),
    (101, 101.1, 100.7, 100.9),
]
push = (100.9, 101.9, 100.8, 101.8)
fail = (101.3, 101.6, 100.65, 100.95)


def build(arm="blend", side=1, **kw):
    p = replace(P, side=side, level=100 - 0.2 * side, stop=100 - 2 * side)
    return Protect(p, Plan(choice=arm, **kw), 0.01, (100, 1.0, 1.0, 100.0))


def setup(h, last=push):
    feed(h, 0)
    for i, r in enumerate([*bars, last], 1):
        feed(h, i, *r)


class Protection(unittest.TestCase):
    def test_geometry(self):
        check()
        self.assertEqual(pattern([*bars, push]), ("trail", 101.6, 100.7))
        self.assertEqual(pattern([*bars, fail]), ("reject", 101.6, 100.7))
        self.assertIsNone(pattern([*bars, (101.4, 101.7, 101, 101.6)]))
        self.assertIsNone(pattern([*bars[:4], bars[2], push]))
        with self.assertRaises(ValueError):
            pattern(bars)

    def test_sign_and_no_retroactive_stop(self):
        for d in (-1, 1):
            h = build(side=d)
            setup(h, (100.85, 101.9, 99, 101.8))
            self.assertAlmostEqual(h.stop, 100 + d * 0.69)
            self.assertEqual(h.q, 1)
            self.assertEqual(h.watch, START + 6300)
            feed(h, 7, 101.7, 101.8, 100, 100.4)
            self.assertEqual(h.tag, "stop")
            self.assertGreater(h.cash, 0)
            self.assertEqual(h.ledger()["moves"], 1)

    def test_fees_and_slip(self):
        for d in (-1, 1):
            h = build(side=d, fee=19, slip=5)
            feed(h, 0)
            for i, r in enumerate([*bars[:-1], (101, 101.1, 100.4, 100.9), push], 1):
                feed(h, i, *r)
            self.assertFalse(h.watch)
            self.assertEqual(h.stop, h.p.stop)

    def test_half_not_same_close(self):
        for d in (-1, 1):
            h = build(side=d, slip=5)
            setup(h, fail)
            self.assertTrue(h.request)
            self.assertFalse(h.trim)
            self.assertEqual(h.q, 1)
            feed(h, 7, volume=0)
            self.assertEqual(h.q, 1)
            feed(h, 8, 100.7, 101.3, 100, 101.1, rate=0.0001)
            self.assertAlmostEqual(h.partial, (100 + d * 0.7) * (1 - d * 0.0005))
            self.assertEqual(h.trim, "harvest")
            self.assertEqual(h.q, 0.5)
            self.assertGreaterEqual(h.pnl(h.stop * (1 - d * 0.0005)), -1e-9)
            feed(h, 9, 101, 105, 100.6, 103.9)
            self.assertEqual(h.ledger()["tag"], "recovery")

    def test_stop_priority(self):
        h = build()
        setup(h, fail)
        feed(h, 7, 97, 101, 96, 98)
        self.assertEqual(h.tag, "gap_stop")
        self.assertFalse(h.bank)
        self.assertLess(h.cash, 0)

    def test_entry_and_gap(self):
        for k in (1, 4, 6):
            h = build()
            feed(h, 0)
            for i, r in enumerate([*bars, push], 1):
                feed(h, i, *r, volume=int(k != i))
            self.assertFalse(h.watch)
        h = build()
        for i, r in enumerate([(100, 101, 99.9, 100.8), *bars[1:], push]):
            feed(h, i, *r)
        self.assertEqual(h.start, START)
        self.assertFalse(h.watch)

    def test_timeframe_completeness(self):
        for arm, bar, n in [("slow", 900, 4), ("blend", 60, 15)]:
            for gap in (0, n * 3 + 1):
                h = build(arm, bar=bar)
                for i in range(n):
                    feed(h, i)
                for k, r in enumerate([*bars, push], 1):
                    for j in range(n):
                        feed(h, k * n + j, *r, volume=int(k * n + j != gap))
                self.assertEqual(bool(h.watch), gap == 0)

    def test_assignment(self):
        for m in ("crypto", "stock"):
            self.assertNotEqual(select("split", m), select("inverse", m))
        for k, r in (
            ("guard", push),
            ("guard", fail),
            ("reject", push),
            ("trail", fail),
            ("split", fail),
            ("inverse", push),
        ):
            h = build(k)
            setup(h, r)
            self.assertFalse(h.watch)
        with self.assertRaises(ValueError):
            build("wrong")

    def test_existing_protection_dominates(self):
        h = build()
        feed(h, 0)
        for i, r in enumerate([*bars, (101.6, 102.1, 100.6, 101.8)], 1):
            feed(h, i, *r)
        self.assertTrue(h.be)
        self.assertFalse(h.watch)
        self.assertEqual(len(h.revisions), 0)

    def test_tighter_only(self):
        h = build()
        setup(h)
        h.accept(START + 7200, "trail", 101.7, 100.5)
        self.assertEqual(len(h.revisions), 1)
        self.assertAlmostEqual(h.stop, 100.69)
