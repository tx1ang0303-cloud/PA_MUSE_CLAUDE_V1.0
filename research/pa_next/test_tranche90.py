"""PA90 causal examples with two or three sale events, long and short."""

import unittest
from types import SimpleNamespace

import numpy as np

from swing87_engine import policy
from test_swing87 import T, plan, px
from tranche90_trade import Legs, check, intact, splittable
from wave71_rank import FOUR

SPEC = {"lotSz": "1", "minSz": "1"}


def trade(arm="staged", d=1, lots=4, levels=(115.1,), cost=None):
    p = plan(d=d)

    def pivots(p):
        return [(x if d > 0 else 200 - x, T - 2 * FOUR) for x in levels]

    return Legs(
        p,
        policy("clock", [p], cost or {}),
        0.1,
        (lots, 4.0, 1.0, 100.0),
        arm=arm,
        specs={"A": SPEC},
        levels=SimpleNamespace(get=pivots),
    )


def bar(x, i, o, h, l, c, v=1, rate=0, last=False):
    x.step(T + i * 900, px(i, o, h, l, c, x.d, v), rate, last)


def openpos(*args, **kwargs):
    x = trade(*args, **kwargs)
    bar(x, 0, 100, 102, 98, 101)
    return x


def series(values, d=1):
    a = np.ones((len(values) * 16, 6))
    a[:, 0] = np.arange(len(a)) * 900 + T - len(a) * 900
    a[:, 2 if d > 0 else 3] = np.repeat(values, 16) * d
    return a


class TestPivots(unittest.TestCase):
    def test_hash(self):
        check()

    def test_intact(self):
        for d in (1, -1):
            a = series([1, 6, 4, 5, 3, 2, 1], d)
            self.assertEqual(
                intact(a, T, d), ((5 * d, T - 4 * FOUR), (6 * d, T - 6 * FOUR))
            )

    def test_retest_equal(self):
        self.assertEqual(intact(series([1, 3, 2, 3]), T, 1), ())

    def test_missing_or_closed(self):
        a = series([1, 3, 2, 1])
        a[31, 5] = 0
        self.assertFalse(intact(a, T, 1))
        self.assertFalse(intact(np.delete(a, 51, axis=0), T, 1))

    def test_later_ignored(self):
        a = series([1, 3, 2])
        future = a[-16:].copy()
        future[:, 0] += FOUR
        future[:, 2] = 400
        self.assertEqual(intact(np.concatenate([a, future]), T, 1), intact(a, T, 1))

    def test_first_qualified(self):
        self.assertAlmostEqual(openpos("near", levels=[108.1, 118.1]).first, 108)
        self.assertAlmostEqual(openpos("shelf", levels=[108.1, 118.1]).first, 118)
        self.assertFalse(openpos("shelf", levels=[120.1]).first)


class TestTranches(unittest.TestCase):
    def test_through_one_tick(self):
        x = openpos()
        bar(x, 1, 101, 115, 99, 111)
        self.assertFalse(x.part)
        bar(x, 2, 111, 115.1, 109, 114)
        self.assertEqual(x.reason, "pivot")
        self.assertAlmostEqual(x.price, 115)

    def test_no_entry_bar(self):
        x = trade()
        bar(x, 0, 100, 119, 99, 112)
        self.assertFalse(x.part)
        self.assertTrue(x.h.be)

    def test_stop_precedes_limit(self):
        x = openpos()
        bar(x, 1, 101, 132, 89, 113)
        self.assertEqual(x.tag, "stop")
        self.assertFalse(x.part)

    def test_symmetric(self):
        for d in (1, -1):
            x = openpos(d=d)
            bar(x, 1, 101, 132, 101, 130)
            self.assertEqual(x.fraction, 0.25)
            bar(x, 2, 130, 141, 129, 140)
            self.assertEqual(x.tag, "target")
            self.assertEqual(x.fraction, 0)
            self.assertAlmostEqual(x.gross, 100)
            self.assertAlmostEqual(x.cost, (800 + 100 * d) * 0.0014)

    def test_defense_and_recovery(self):
        x = openpos()
        x.h.cut = True
        bar(x, 1, 99, 132, 98, 119)
        self.assertEqual(x.tag, "recovery")
        self.assertEqual(x.reason, "defense")
        self.assertFalse(x.quarter)

    def test_one_half_no_extra(self):
        x = openpos("one")
        bar(x, 1, 101, 116, 100, 111)
        bar(x, 2, 112, 122, 110, 121)
        self.assertEqual(x.fraction, 0.5)
        self.assertEqual(x.price, 110)
        self.assertTrue(x.h.tp)

    def test_quarter_step(self):
        self.assertFalse(splittable(6, SPEC))
        self.assertFalse(splittable(4, {"lotSz": "1", "minSz": "2"}))
        self.assertTrue(splittable(0.04, {"lotSz": ".01", "minSz": ".01"}))
        x = openpos("third", lots=2)
        bar(x, 1, 101, 135, 101, 134)
        self.assertEqual(x.fraction, 0.5)

    def test_funding_after_sales(self):
        x = openpos()
        bar(x, 1, 101, 116, 101, 115, rate=0.001)
        bar(x, 2, 115, 132, 114, 131, rate=0.001)
        bar(x, 3, 131, 135, 128, 131, rate=0.001, last=True)
        self.assertAlmostEqual(x.carry, (101 * 4 + 115 * 2 + 131) * 0.001)
        self.assertAlmostEqual(x.half_net, 30 - 0.0014 * 430 - 0.202)

    def test_advance_after_close(self):
        for d in (1, -1):
            x = openpos("brake", d=d)
            bar(x, 1, 106, 113, 105, 112)
            self.assertFalse(x.part)
            self.assertAlmostEqual(d * (x.halfstop - 100), 4.9)
            bar(x, 2, 110, 113, 104, 105)
            self.assertEqual(x.reason, "brake")
            self.assertAlmostEqual(d * (x.price - 100), 4.9)
            self.assertFalse(x.tag)

    def test_gap_slip(self):
        x = openpos("brake", cost={"fee": 19, "slip": 5})
        bar(x, 1, 106, 113, 105, 112)
        bar(x, 2, 102, 104, 101, 103)
        self.assertAlmostEqual(x.price, 102 * 0.9995)

    def test_skip_empty(self):
        x = openpos("brake")
        bar(x, 1, 106, 113, 105, 112)
        bar(x, 2, 102, 104, 101, 103, v=0)
        self.assertFalse(x.part)
        bar(x, 3, 102, 104, 101, 103)
        self.assertEqual(x.price, 102)

    def test_minute_wait(self):
        x = trade("early", cost={"bar": 60})
        for i in range(30):
            z = np.array(
                [
                    T + 60 * i,
                    *((100, 101, 99, 100) if not i else (106, 108, 105, 107)),
                    1,
                ]
            )
            x.step(T + i * 60, z, 0)
            if i < 29:
                self.assertFalse(x.halfstop)
        self.assertAlmostEqual(x.halfstop, 104.9)


class TestCoverage(unittest.TestCase):
    def enter(self, kind="near_safe", d=1):
        from tranche90_extra import Protected
        from tranche90_extra import check as check_more

        check_more()
        p = plan(d=d)
        obj = Protected(
            p,
            policy("clock", [p], {}),
            0.1,
            (4, 4, 1, 100),
            kind=kind,
            specs={"A": SPEC},
            levels=SimpleNamespace(get=lambda p: [(100 + 6.1 * d, T - 2 * FOUR)]),
        )
        bar(obj, 0, 100, 102, 98, 101)
        return obj

    def test_net_floor(self):
        for d in (1, -1):
            x = self.enter(d=d)
            bar(x, 1, 101, 107, 100, 105)
            self.assertEqual(x.reason, "pivot")
            self.assertTrue(x.history)
            self.assertGreater(x.net(x.h.stop), 0)
            self.assertLess(d * (x.h.stop - 100), 0)
            bar(x, 2, 105, 106, 91, 95)
            self.assertGreater(x.cash, 0)

    def test_bank_floor(self):
        for d in (-1, 1):
            x = self.enter(kind="near_bank", d=d)
            bar(x, 1, 101, 107, 100, 105)
            self.assertGreaterEqual(x.net(x.h.stop), x.half_net)
            self.assertGreater(d * (x.h.stop - 100), 0)

    def test_carry_updates_only_after_close(self):
        x = self.enter()
        bar(x, 1, 101, 107, 100, 105)
        old = x.h.stop
        bar(x, 2, 105, 106, 101, 105, rate=0.003)
        self.assertGreater(x.h.stop, old)
        self.assertEqual(len(x.history), 2)

    def test_gap_can_overrun(self):
        x = self.enter()
        bar(x, 1, 101, 107, 100, 105)
        bar(x, 2, 92, 94, 91, 92)
        self.assertEqual(x.tag, "gap_stop")
        self.assertLess(x.cash, 0)

    def test_no_retroactive_fill(self):
        x = self.enter(kind="near_bank")
        bar(x, 1, 101, 107, 97, 98)
        self.assertFalse(x.tag)
        self.assertTrue(x.h.due)
        bar(x, 2, 105, 107, 100, 105, v=0)
        self.assertFalse(x.tag)
        bar(x, 3, 94, 95, 93, 94)
        self.assertEqual(x.tag, "crossed")
        self.assertAlmostEqual(x.h.x, 94)
