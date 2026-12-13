import unittest
from dataclasses import replace

import numpy as np

from follow73_data import Breakout, check
from follow73_trade import Follow, Timer
from trend70_data import START
from wave71_rank import DAY, FOUR

P = Breakout("A", "crypto", 1, "B", 1, START, START, 100.0, 98.0, 2.0, 0.3, 5, 24, 99.8)


def new(arm="both", d=1, **kw):
    p = replace(P, side=d, level=100 - 0.2 * d, stop=100 - 2 * d)
    return Follow(p, Timer(arm=arm, **kw), 0.01, (100, 1.0, 1.0, 100.0))


def feed(h, i, o=100.0, high=100.9, low=99.7, c=100.4, volume=1, rate=0):
    t = START + i * h.rule.bar
    if h.d == -1:
        o, high, low, c = 200 - o, 200 - low, 200 - high, 200 - c
    h.step(t, np.array([t, o, high, low, c, volume]), rate)


def advance(h, end=80, missing=-1):
    for i in range(end):
        if i == missing:
            h.step(START + 900 * i, None, 0)
        elif i >= 64:
            feed(h, i, 100.7, 101.9, 100.5, 101.8)
        elif i >= 48:
            feed(h, i, 100.3, 101.1, 100.1, 100.7)
        else:
            feed(h, i)


def weak(h):
    for i in range(32):
        feed(h, i, 100, 100.2, 99.3, 99.6)


class Continuation(unittest.TestCase):
    def test_freeze(self):
        check()
        with self.assertRaises(ValueError):
            Timer(arm="tuned")

    def test_short(self):
        h = new("extend", -1)
        advance(h)
        self.assertTrue(h.extended)
        self.assertLess(h.stop, h.e)
        self.assertGreaterEqual(h.pnl(h.stop), h.gate)

    def test_exact_schedule(self):
        h = new("extend")
        advance(h, 79)
        self.assertFalse(h.extended)
        feed(h, 79, 100.7, 101.9, 100.5, 101.8)
        self.assertEqual(h.extended, h.start + 5 * FOUR)
        self.assertEqual(h.rule.timeout, 3 * DAY)
        self.assertGreaterEqual(h.pnl(h.stop), 0.5 * h.mark20)

    def test_only_one_close(self):
        h = new()
        for i in range(16):
            feed(h, i, 100, 100.2, 99.3, 99.6)
        self.assertFalse(h.cut)

    def test_cut_on_next_open(self):
        h = new()
        weak(h)
        self.assertEqual(h.scheduled, h.start + 2 * FOUR)
        self.assertEqual(h.q, 1)
        feed(h, 32, 99.5, 99.9, 99.1, 99.4)
        self.assertEqual((h.partial, h.q, h.trim), (99.5, 0.5, "defense"))

    def test_failed_short(self):
        h = new("fail", -1)
        weak(h)
        feed(h, 32, 99.5, 99.9, 99.1, 99.4)
        self.assertEqual((h.partial, h.q), (100.5, 0.5))

    def test_prior_stop_first(self):
        h = new()
        weak(h)
        feed(h, 32, 96, 99, 95, 98)
        self.assertEqual((h.tag, h.q, h.trim), ("gap_stop", 0, ""))

    def test_failed_control(self):
        h = new("extend")
        weak(h)
        self.assertTrue(h.failure)
        self.assertFalse(h.scheduled or h.cut)

    def test_original_cut_only_once(self):
        h = new()
        for i in range(32):
            feed(h, i, 100, 100.2, 98.4, 98.6)
        self.assertEqual((h.part, h.q, h.scheduled), (START + 17 * 900, 0.5, 0))

    def test_missing(self):
        h = new()
        advance(h, missing=51)
        self.assertEqual(h.gaps, 1)
        self.assertFalse(h.valid or h.extended)

    def test_close_without_volume(self):
        h = new()
        advance(h, 79)
        feed(h, 79, 100.7, 101.9, 100.5, 101.8, volume=0)
        self.assertFalse(h.extended or h.valid)

    def test_net_after_funding(self):
        h = new()
        advance(h, 79)
        feed(h, 79, 100.7, 101.9, 100.5, 101.8, rate=0.01)
        self.assertTrue(h.trending)
        self.assertFalse(h.extended)

    def test_lock_vs_extension(self):
        for arm in ("base", "lock", "extend", "both", "peak"):
            h = new(arm)
            advance(h)
            for i in range(80, 96):
                feed(h, i, 101.6, 101.85, 101.55, 101.65)
            self.assertEqual(h.tag, "time" if arm in ("base", "lock") else "")
            self.assertEqual(h.active > 0, arm != "base")

    def test_72h_max(self):
        h = new()
        advance(h)
        for i in range(80, 288):
            feed(h, i, 101.6, 101.85, 101.55, 101.65)
        self.assertEqual((h.tag, h.end), ("time", START + 3 * DAY))

    def test_next_bar_gap(self):
        h = new("extend")
        advance(h)
        feed(h, 80, 98, 100, 97, 99)
        self.assertEqual((h.x, h.tag), (98, "gap_stop"))
        self.assertGreater(h.ledger()["miss"], 0)

    def test_never_loosen(self):
        h = new("extend", slip=5, fee=19)
        advance(h)
        previous = h.stop
        for i in range(80, 96):
            feed(h, i, 102.4, 103.5, 102, 103)
            self.assertGreaterEqual(h.stop, previous)
            previous = h.stop
        self.assertGreaterEqual(h.pnl(h.stop * 0.9995), h.gate)

    def test_crossed_does_not_backfill(self):
        h = new("peak")
        advance(h)
        feed(h, 80, 101.6, 103.8, 101.45, 101.5)
        self.assertTrue(h.due)
        self.assertFalse(h.tag)
        feed(h, 81, 101.4, 101.9, 101.35, 101.6)
        self.assertEqual((h.tag, h.x), ("crossed", 101.4))
