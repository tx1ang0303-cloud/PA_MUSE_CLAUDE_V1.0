"""Synthetic mirrored paths and causal boundary cases."""

import unittest
from dataclasses import replace

import numpy as np

from second84_cost import confirm, geometry
from second84_reconcile import audit_shape
from second84_signal import HOUR, check, choose, count, opportunities, simulate
from second84_verify import feature, slope
from trend70_data import START
from wave71_rank import DAY

SPEC = {
    "market": "crypto",
    "tickSz": ".01",
    "ctVal": ".001",
    "lotSz": "1",
    "minSz": "1",
}
N = 480 * 4


def tape(d=1):
    a = np.zeros((N, 6))
    a[:, 0] = START + np.arange(-N, 0) * 900
    a[:, 5] = 5
    a[:, 1:5] = [90, 92, 88, 90]
    for i, v in enumerate(
        (
            [120, 140, 119, 121],
            [121, 125, 110, 111],
            [112, 130, 111, 125],
            [109, 114, 108, 112],
        )
    ):
        a[N - 16 + 4 * i : N - 12 + 4 * i, 1:5] = v
    if d < 0:
        a[:, 1:5] = 220 - a[:, [1, 3, 2, 4]]
    return a


def signals(a, d=1, rank=1, day=START):
    return list(
        opportunities(
            "UNIT", SPEC, a, {("UNIT", day): (0.4 * d, rank, 4, 12)}, START, START + DAY
        )
    )


def plan(d=1):
    return signals(tape(d), d)[0]


class CountChecks(unittest.TestCase):
    def test_geometry(self):
        check()
        confirm()
        for d in (1, -1):
            a = tape(d)
            p = plan(d)
            self.assertEqual(p.attempt, 2)
            self.assertEqual(p.t, START)
            self.assertEqual(p.pole_time, START - 4 * HOUR)
            self.assertEqual(p.recovery, START - 2 * HOUR)
            self.assertTrue(p.valid("quality"))
            self.assertFalse(p.valid("first"))
            self.assertEqual(p.entry, 114.01 if d > 0 else 105.99)
            self.assertEqual(p.stop, 107.99 if d > 0 else 112.01)
            z = geometry(p, a)
            self.assertEqual(z["length_a"], 30)
            self.assertEqual(z["length_b"], 22)
            self.assertTrue(z["reclaim"])
            self.assertFalse(z["higher"])
            raw = {"UNIT": (a, [])}
            feature(p, a, slope(raw), 0.01)
            audit_shape(p, raw, {k: str(v) for k, v in z.items()})

    def test_pending_first(self):
        a = tape()
        a[-8:-4, 1:5] = [111, 122, 111, 120]
        p = signals(a)[0]
        self.assertEqual(p.attempt, 1)
        self.assertEqual(p.recovery, 0)
        self.assertFalse(p.valid("second"))
        self.assertTrue(p.valid("first"))

    def test_prefix_and_rank(self):
        for d in (1, -1):
            a = tape(d)
            last = a[-1:].repeat(16, axis=0)
            last[:, 0] = START + np.arange(16) * 900
            last[:, 1:5] = [120, 213, 5, 20]
            self.assertEqual(signals(np.vstack([a, last]), d)[0], plan(d))
            self.assertFalse(signals(a[1:], d))
            self.assertFalse(signals(a[:-1], d))
            self.assertFalse(signals(a, d, rank=4))
            self.assertFalse(signals(a, d, day=START + DAY))
            self.assertFalse(signals(np.delete(a, 721, axis=0), d))

    def test_real_prints(self):
        for sl in (slice(-4, -3), slice(-16, -12), slice(-8, -4)):
            a = tape()
            a[sl, 5] = 0
            self.assertFalse(signals(a))

    def test_stale_earlier_interval(self):
        a = tape()
        a[-62, 5] = 0
        a[-62, 2] = 321
        p = signals(a)[0]
        self.assertEqual(p, plan())
        feature(p, a, slope({"UNIT": (a, [])}), 0.01)

    def test_outside_invalid(self):
        a = tape()
        a[-8:-4, 3] = 102
        self.assertFalse(signals(a))
        self.assertEqual(count([10, 9, 10, 8, 9, 7], [5, 4, 6, 3, 5, 2]), (0, 0))

    def test_repeated_rise_inside_and_decline(self):
        self.assertEqual(
            count([12, 11, 10, 11, 11, 12, 11, 10], [6, 5, 4, 5, 5, 6, 4, 3]), (2, 3)
        )

    def test_pole_tie_and_stop_floor(self):
        a = tape()
        a[-20:-16, 2] = 140
        self.assertEqual(signals(a)[0].pole_time, START - 4 * HOUR)
        a = tape()
        a[-16:, 1:5] = 110 + (a[-16:, 1:5] - 110) * 0.1
        p = signals(a)[0]
        self.assertGreaterEqual(p.R, 0.012 * p.entry - 1e-9)
        self.assertTrue(p.R < 0.012 * p.entry + 0.01 and p.stop < p.first_stop)

    def test_policy_priority(self):
        p = plan()
        control = replace(p, attempt=0, score=p.score - 0.5)
        self.assertEqual(choose([control, p], "join"), [control])
        self.assertEqual(choose([control, p], "second"), [p])
        self.assertEqual(choose([p, replace(control, t=p.t + HOUR)], "join"), [p])
        self.assertFalse(choose([replace(p, room=0.99)], "quality"))
        self.assertTrue(choose([replace(p, room=1.0)], "space"))

    def test_failure_to_reclaim(self):
        a = tape()
        a[-1, 4] = 110
        p = signals(a)[0]
        self.assertFalse(geometry(p, a)["reclaim"])
        a[-4:, 1:5] = [111, 114, 109, 113]
        a[-12:-8, 3] = 107
        p = signals(a)[0]
        self.assertTrue(geometry(p, a)["higher"])


def replay(hit, delay=0, d=1, bar=900, stop=False):
    p = plan(d)
    z = np.array(
        [
            [
                p.t + i * bar,
                112.0,
                115 if i == hit else 113.0,
                106 if stop and i == hit else 111.0,
                112.0,
                4.0,
            ]
            for i in range(2 * 3600 // bar)
        ]
    )
    if d < 0:
        z[:, 1:5] = 220 - z[:, [1, 3, 2, 4]]
    return simulate(
        [p],
        {p.s: (z, [])},
        {p.s: SPEC},
        {p.s: {}},
        "second",
        p.t,
        p.t + 2 * HOUR,
        {"delay": delay, "bar": bar},
    )


class Execution(unittest.TestCase):
    def test_expiry_boundary(self):
        for bar in (60, 900):
            for d in (-1, 1):
                b = replay(3600 // bar, d=d, bar=bar)
                self.assertEqual(b.log[-1]["action"], "expiry")
                self.assertEqual(b.log[-1]["t"], START + HOUR)
                self.assertEqual(len(b.trades), 0)
                b = replay(3600 // bar - 1, d=d, bar=bar)
                self.assertEqual(b.trades[0]["start"], START + HOUR - bar)

    def test_delay(self):
        self.assertFalse(replay(0, 900).trades)
        self.assertFalse(replay(4, 900).trades)
        self.assertEqual(replay(3, 900).trades[0]["start"], START + 2700)

    def test_stop_first(self):
        for d in (-1, 1):
            z = replay(1, d=d, stop=True).trades[0]
            self.assertEqual(z["tag"], "stop")
            self.assertLess(z["net"], 0)
            self.assertFalse(z["part"])
