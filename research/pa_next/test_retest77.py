"""Boundary tests for deferred decisions. Prices are mirrored for shorts."""

import unittest
from dataclasses import replace

from retest77_trade import ARMS, Plan, Retest, check
from test_follow73 import P, feed
from test_retain76 import setup
from trend70_data import START


def trade(kind="confirm", d=1, **opts):
    p = replace(P, side=d, level=100 - 0.2 * d, stop=100 - 2 * d)
    return Retest(p, Plan(choice=kind, fee=14, **opts), 0.01, (100, 1.0, 1.0, 100.0))


def second(h):
    feed(h, 3, 100.8, 100.9, 100.35, 100.48)


class RetestCases(unittest.TestCase):
    def test_hash(self):
        check()

    def test_two_closes_and_next_open(self):
        for d in (-1, 1):
            h = trade(d=d, slip=5)
            setup(h)
            self.assertEqual(h.watch, START + 2700)
            self.assertFalse(h.request or h.cut or h.bank)
            self.assertAlmostEqual(h.line_room, 0.5)
            self.assertAlmostEqual(h.entry_room, 0.4)
            self.assertAlmostEqual(h.watch_fees, 0.14)
            second(h)
            self.assertEqual(h.state, "confirmed")
            self.assertEqual(h.request, START + 3600)
            self.assertFalse(h.part)
            feed(h, 4, 100.6, 101.0, 100.42, 100.75)
            self.assertAlmostEqual(h.partial, (100 + 0.6 * d) * (1 - 0.0005 * d))
            self.assertEqual(h.bank, START + 4500)
            self.assertEqual(h.wanted_at, h.bank)
            self.assertGreaterEqual(h.pnl(h.stop * (1 - 0.0005 * d)), -1e-10)

    def test_no_retries(self):
        h = trade()
        setup(h)
        feed(h, 3, 100.7, 101.8, 100.6, 101.6)
        feed(h, 4, 101.6, 101.7, 100.36, 100.52)
        feed(h, 5, 100.52, 100.58, 100.3, 100.33)
        self.assertEqual(h.state, "unconfirmed")
        self.assertFalse(h.request or h.cut)

    def test_controlled_delay(self):
        for k in ("confirm", "wait", "guard"):
            h = trade(k)
            setup(h)
            feed(h, 3, 100.80, 101.8, 100.7, 101.3)
            self.assertEqual(h.cut, k == "wait")

    def test_touch_is_not_through(self):
        h = trade()
        setup(h)
        feed(h, 3, 100.8, 101.0, 100.35, 100.55)
        self.assertFalse(h.request)

    def test_initial_stop(self):
        for d in (-1, 1):
            h = trade(d=d)
            setup(h)
            second(h)
            feed(h, 4, 97, 99, 96, 98)
            self.assertEqual(h.tag, "gap_stop")
            self.assertFalse(h.bank)

    def test_cannot_use_impossible_open(self):
        h = trade()
        setup(h)
        second(h)
        feed(h, 4, volume=0)
        self.assertFalse(h.bank)
        feed(h, 5, 100.45, 101.2, 100.4, 101.1)
        self.assertAlmostEqual(h.partial, 100.45)

    def test_missed_window(self):
        for k in ("confirm", "wait"):
            for empty in (True, False):
                h = trade(k)
                setup(h)
                if empty:
                    h.step(START + 2700, None, 0)
                else:
                    feed(h, 3, volume=0)
                self.assertEqual(h.state, "missing")
                feed(h, 4, 100.8, 100.9, 100.35, 100.48)
                self.assertFalse(h.cut)

    def test_early_protection_wins(self):
        h = trade()
        setup(h)
        feed(h, 3, 100.8, 102.1, 100.38, 100.48)
        self.assertTrue(h.be)
        self.assertEqual(h.state, "managed")
        self.assertFalse(h.cut)

    def test_no_positive_remaining(self):
        for k in ("wait", "confirm"):
            h = trade(k)
            setup(h)
            feed(h, 3, 100.8, 101.0, 99.0, 99.6)
            self.assertTrue(h.followed)
            self.assertEqual(h.state, "nonpositive")
            self.assertFalse(h.cut)

    def test_runner_only_on_second(self):
        for d in (-1, 1):
            for k in ("half", "runner"):
                for follow in (False, True):
                    h = trade(k, d)
                    setup(h)
                    if follow:
                        second(h)
                    else:
                        feed(h, 3, 100.8, 101.0, 100.55, 100.87)
                    self.assertEqual(h.bank, START + 3600)
                    self.assertEqual(bool(h.wanted_at), k == "half" or follow)
                    self.assertEqual(h.q, 0.5)
                    if not h.wanted_at:
                        self.assertEqual(h.stop, h.p.stop)

    def test_runner_crossed(self):
        h = trade("runner")
        setup(h)
        feed(h, 3, 100.8, 100.9, 99, 99.3)
        self.assertTrue(h.due)
        self.assertEqual(h.stop, 98)
        feed(h, 4, 99.1, 99.9, 98.6, 99.6)
        self.assertEqual(h.tag, "crossed")

    def test_terminal_not_decision(self):
        for k in ARMS:
            h = trade(k)
            setup(h)
            feed(h, 3, 97.9, 99, 97, 98.1)
            self.assertEqual(h.ledger()["state"], "terminal")

    def test_minute_confirmation(self):
        for gap in (True, False):
            for k in ("confirm", "runner"):
                h = trade(k, bar=60)
                for i in range(60):
                    if i == 51 and gap:
                        h.step(START + i * 60, None, 0)
                    elif i < 15:
                        feed(h, i, 100, 101.7, 99.8, 101.5)
                    elif i < 30:
                        feed(h, i, 101.5, 101.8, 101.2, 101.6)
                    elif i < 45:
                        feed(h, i, 101.5, 101.6, 100.55, 100.8)
                    else:
                        feed(h, i, 100.8, 100.9, 100.35, 100.48)
                    if i < 59:
                        self.assertFalse(h.wanted_at)
                if k == "confirm":
                    self.assertEqual(h.request, 0 if gap else START + 3600)
                    self.assertFalse(h.bank)
                else:
                    self.assertEqual(h.bank, START + 2760)
                    self.assertEqual(h.wanted_at, 0 if gap else START + 3600)
