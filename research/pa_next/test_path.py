"""Adversarial clocks and money tests. No archived files needed."""

import unittest
from dataclasses import replace

import numpy as np

from depth_extract import trigger
from lock_depth import Execution
from minute import walk
from path_effects import barriers, effects, horizon, marks
from path_study import pulled
from path_verify import recheck
from retest_study import reservation
from test_follow import scenario
from test_timing import T


def trade(p, b, kind="pullback", arm=T + 60, owner="system"):
    return walk(
        p,
        p.partial,
        0.01,
        b[15:],
        {},
        "swing",
        owner=owner,
        order="capped",
        hours=72,
        funding_guard=True,
        premise=p.partial,
        stage_rule="reserve",
        overlay="staged",
        not_before=arm,
        entry_test=kind,
    )


def signal(p, b):
    z, arm = reservation(p, b, True)
    return pulled(p, b, z, arm, 0.01)


class Paths(unittest.TestCase):
    def test_exact_reject_once(self):
        for d in (1, -1):
            p, b = scenario(d)
            self.assertIsNone(trade(p, b, "exact"))
            self.assertFalse(recheck(p, b, "confirm0", 0.01)[-1])

    def test_penetrate_not_touch(self):
        for d in (1, -1):
            p, b = scenario(d)
            b[16, 3 if d == 1 else 2] = p.entry
            self.assertEqual(signal(p, b).hit, T + 120)
            self.assertEqual(recheck(p, b, "return", 0.01)[1], T + 120)
            b[16, 3 if d == 1 else 2] = p.entry - 0.01 * d
            self.assertEqual(signal(p, b).hit, T + 60)

    def test_bar_order(self):
        p, b = scenario()
        b[16, 1:5] = [104, 115, 102, 103]
        b[17, 3] = 97
        e = trade(p, b)
        self.assertEqual((e["reason"], e["exit_end"], e["first"]), ("stop", T + 180, 0))
        self.assertTrue(e["ambiguous"])

    def test_gap_stop_paid(self):
        for d in (1, -1):
            p, b = scenario(d)
            b[16, 1:5] = p.stop - d
            e = trade(p, b)
            self.assertEqual(
                (e["entry"], e["final_px"], e["reason"]),
                (p.entry, p.stop - d, "gap_stop"),
            )

    def test_spent_even_on_open(self):
        p, b = scenario()
        b[16, 1:5] = [109, 110, 102, 103]
        self.assertEqual(signal(p, b).reason, "spent")
        self.assertIsNone(trade(p, b))
        b[16, 1:5] = [104, 108, 103, 104]
        self.assertIsNone(trade(p, b))

    def test_exclude_idle(self):
        p, b = scenario()
        b[16:, 5] = 0
        self.assertEqual(signal(p, b).reason, "expired")
        self.assertIsNone(trade(p, b))

    def test_manual_never_enters(self):
        p, b = scenario()
        with self.assertRaises(ValueError):
            trade(p, b, owner="manual")
        with self.assertRaises(ValueError):
            trade(p, b, arm=T)
        with self.assertRaises(ValueError):
            trade(p, b, kind="other")

    def test_opposite_tape(self):
        for d in (1, -1):
            ticks = [(10, 1, 100 + d, 1), (11, 2, 100, 1), (12, 3, 100 - 0.01 * d, 1)]
            self.assertEqual(
                trigger(
                    dict(kind="entry", through=str(100 - 0.01 * d), rule="return"),
                    ticks,
                    dict(side=d, entry="100"),
                ),
                12,
            )

    def test_cross_minute(self):
        p, _ = scenario()
        p = replace(p, market="stock")
        at = (T + 60) * 1000 + 50
        s = dict(
            at=at,
            symbol=p.symbol,
            snapshot=at - 3000,
            last=at - 100,
            changes=1,
            asks=[[102, 1]],
            bids=[[101, 1]],
        )
        engine = Execution(
            {(p.key, "return", "entry"): {1000: s}},
            "return",
            14,
            1000,
            rules=("return",),
        )
        self.assertIsNone(
            engine(p, dict(key=p.key, entry_time=T, entry=p.entry, first=0, trim=0), 1)
        )
        self.assertEqual(engine.log[0]["status"], "cross_minute")

    def test_deadline_first_actual_trade(self):
        p, b = scenario()
        p = replace(p, exit_by=T + 60)
        e = dict(entry_time=T, entry=103, side=1, unit=5)
        b[16, 5] = 0
        w, last = horizon(p, e, b)
        f = np.array([[T, 0.03], [T + 120, 0.001]])
        v = list(marks(p, e, w, last, b, f))
        self.assertEqual(
            (v[0]["at"], v[0]["lag"], sum(r["capped"] for r in v)), (T + 120, 60, 5)
        )
        self.assertAlmostEqual(v[0]["funding"], -0.102 / 5)
        with self.assertRaises(ValueError):
            horizon(p, e, np.delete(b, 16, axis=0))

    def test_split_gap_stop_cash(self):
        p, b = scenario()
        b[16, 1:5] = [109, 110, 95, 100]
        e = dict(entry_time=T, entry=103, side=1, unit=5, half=108)
        r = barriers(p, e, b[15:], T + 600, b, np.empty((0, 2)), True)
        self.assertEqual((r["first"], r["at"], r["px"]), (T + 60, T + 60, 98))
        self.assertAlmostEqual(r["net"], -0.0014 * 206 / 5)
        b[16, 1] = 104
        self.assertEqual(
            barriers(p, e, b[15:], T + 600, b, np.empty((0, 2)), True)["first"], 0
        )

    def test_short_impact(self):
        a = dict(side=-1, entry_time=T, unit=2, entry=100, stress_r=-1.0)
        b = dict(a, entry_time=T + 60, entry=101, stress_r=0.5)
        (r,) = effects(
            {"k": a}, {"k": b}, {"k": dict(net=-3, risk=3)}, {"k": dict(net=1, risk=2)}
        )
        self.assertAlmostEqual(r["price"], 1.5 * (1 - 0.0014))
        self.assertAlmostEqual(r["size"], -0.5)
        self.assertEqual(r["delay"], 60)
        self.assertAlmostEqual(r["change"], 4)
