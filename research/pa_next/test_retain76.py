import unittest
from dataclasses import replace

from retain76_trade import Policy, Retain, check, floor_for, weak
from test_follow73 import P, feed
from trend70_data import START


def build(kind="half", d=1, **kw):
    p = replace(P, side=d, level=100 - 0.2 * d, stop=100 - 2 * d)
    return Retain(p, Policy(policy=kind, fee=14, **kw), 0.01, (100, 1.0, 1.0, 100.0))


def setup(h):
    feed(h, 0, 100, 101.7, 99.8, 101.5)
    feed(h, 1, 101.5, 101.8, 101.2, 101.6)
    feed(h, 2, 101.5, 101.6, 100.55, 100.8)


class RetainTests(unittest.TestCase):
    def test_hash_and_steps(self):
        check()
        self.assertEqual(
            [floor_for(x, 2) for x in (0.499, 0.5, 1.0, 1.5)], [None, -1.0, 0.0, 0.5]
        )

    def test_weak(self):
        p = (10, 12, 9, 11)
        for x in (None, (11, 12, 8, 9), (7, 10, 6, 8), (11, 12, 1, 8)):
            self.assertFalse(weak(p, x))
        self.assertTrue(weak(p, (11, 12, 7, 8)))

    def test_trade_clocks(self):
        for d in (-1, 1):
            h = build(d=d, slip=5)
            setup(h)
            self.assertEqual(h.request, START + 2700)
            self.assertFalse(h.trim)
            self.assertEqual(h.q, 1)
            feed(h, 3, 100.7, 101.0, 100.3, 100.9, rate=0.0001)
            self.assertAlmostEqual(h.partial, (100 + 0.7 * d) * (1 - 0.0005 * d))
            self.assertEqual(h.bank, START + 3600)
            self.assertEqual(h.q, 0.5)
            self.assertEqual(h.trim, "harvest")
            self.assertEqual(h.wanted, 0)
            self.assertGreaterEqual(h.pnl(h.stop * (1 - 0.0005 * d)), -1.0e-10)
            feed(h, 4, 101, 105, 100.6, 104)
            self.assertEqual(h.tag, "recovery")
            self.assertEqual(h.q, 0)

    def test_stop_gap_precedes_half(self):
        for d in (-1, 1):
            h = build(d=d)
            setup(h)
            feed(h, 3, 97.9, 99, 97, 98.1)
            self.assertEqual(h.tag, "gap_stop")
            self.assertFalse(h.bank)

    def test_delay_no_trade(self):
        h = build()
        setup(h)
        feed(h, 3, volume=0)
        self.assertFalse(h.bank)
        feed(h, 4, 100.7, 101.0, 100.3, 100.9)
        self.assertEqual(h.bank, START + 4500)

    def test_protection_not_retroactive(self):
        h = build()
        setup(h)
        feed(h, 3, 100.7, 101, 97, 99)
        self.assertEqual(h.tag, "stop")
        self.assertEqual(h.stop, 98)
        self.assertLess(h.cash, 0)

    def test_no_entry_bar_pattern(self):
        h = build()
        feed(h, 0, 100, 101.7, 99.8, 101.5)
        feed(h, 1, 101.5, 101.6, 100.55, 100.8)
        self.assertFalse(h.request)
        self.assertFalse(h.cut)

    def test_no_synthetic_signal(self):
        h = build()
        feed(h, 0, 100, 101.7, 99.8, 101.5)
        feed(h, 1, 101.5, 101.8, 101.2, 101.6)
        feed(h, 2, volume=0)
        feed(h, 3, 101.5, 101.6, 100.55, 100.8)
        self.assertFalse(h.request)

    def test_minute_signal(self):
        for gap in (False, True):
            h = build(bar=60)
            for j in range(45):
                if j < 15:
                    feed(h, j, 100, 101.7, 99.8, 101.5)
                elif j == 20 and gap:
                    h.step(START + j * 60, None, 0)
                elif j < 30:
                    feed(h, j, 101.5, 101.8, 101.2, 101.6)
                else:
                    feed(h, j, 101.5, 101.6, 100.55, 100.8)
            self.assertEqual(h.request, 0 if gap else START + 2700)
            self.assertFalse(h.bank)

    def test_open_diagnostic(self):
        h = build()
        feed(h, 0, 100, 101.7, 99.8, 101.5)
        feed(h, 1, 100, 101.0, 99.9, 100.05)
        self.assertGreater(h.observed, 1)
        self.assertEqual(h.available, 0)

    def test_funding_at_open(self):
        h = build()
        feed(h, 0, 100, 101.7, 99.8, 101.5)
        feed(h, 1, 101.5, 101.8, 101.2, 101.6, rate=0.001)
        self.assertAlmostEqual(h.available, 1.5 - 201.5 * 0.0014 - 101.5 * 0.001)

    def test_cross_hold_and_exit(self):
        for d in (-1, 1):
            h = build("guard", d)
            feed(h, 0, 100, 102.2, 99.8, 100.1)
            self.assertTrue(h.due)
            self.assertEqual(h.stop, h.p.stop)
            feed(h, 1, 100.1, 101.0, 99.7, 100.0)
            self.assertEqual(h.tag, "crossed")
            b = build("base", d)
            feed(b, 0, 100, 102.2, 99.8, 100.1)
            self.assertFalse(b.due)

    def test_steady_ratchet(self):
        h = build("stair")
        feed(h, 0, 100, 101.7, 99.8, 101.5)
        level = h.stop
        self.assertGreater(level, 100)
        feed(h, 1, 101.0, 101.6, 100.6, 100.7)
        self.assertGreaterEqual(h.stop, level)

    def test_turn_without_partial(self):
        h = build("turn")
        setup(h)
        self.assertEqual(h.request, START + 2700)
        self.assertGreater(h.stop, 100)
        self.assertFalse(h.cut)
        self.assertFalse(h.bank)

    def test_one_r_disables_harvest(self):
        h = build()
        feed(h, 0, 100, 102.2, 99.8, 101.5)
        feed(h, 1, 101.5, 101.8, 101.2, 101.6)
        feed(h, 2, 101.5, 101.6, 100.55, 100.8)
        self.assertFalse(h.request)
