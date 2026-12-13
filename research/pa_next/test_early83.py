import unittest
from dataclasses import replace

import numpy as np

from channel82_wait import Waiting
from early83_signal import (
    ARMS,
    FOUR,
    HOUR,
    Position,
    check,
    choose,
    opportunities,
    simulate,
)
from trend70_data import START
from wave71_rank import DAY

SPEC = {
    "tickSz": ".01",
    "market": "crypto",
    "lotSz": "1",
    "minSz": "1",
    "ctVal": ".001",
}


def history(d=1, hours=1):
    n = 16 * 120
    rows = np.zeros((n + hours * 4, 6))
    rows[:, 0] = START + np.arange(-n, hours * 4) * 900
    rows[:, 5] = 3
    rows[:, 1:5] = [100, 105, 97, 101]
    rows[-hours * 4 - 18 * 16, 3] = 90
    rows[n - 16, 3] = 95
    for i, h in ((4, 111), (10, 113)):
        rows[n + (i - 18) * 16, 2] = h
    rows[n:, 1:5] = [106, 111, 104, 109]
    rows[-4:, 1:5] = [
        [109, 111, 108, 110],
        [110, 114, 109, 112],
        [112, 115, 111, 114],
        [114, 117, 113, 116.5],
    ]
    if d < 0:
        rows[:, 1:5] = 220 - rows[:, [1, 3, 2, 4]]
    return rows


def propose(a, d=1, day=START, rank=1):
    return list(
        opportunities(
            "DEMO", SPEC, a, {("DEMO", day): (0.2 * d, rank, 1, 12)}, START, START + DAY
        )
    )


def plan(d=1, n=1):
    return propose(history(d, n), d)[0]


class Prefix(unittest.TestCase):
    def test_closed_hour_only(self):
        check()
        for d in (1, -1):
            for n in (1, 2, 3):
                x = history(d, n)
                (p,) = propose(x, d)
                self.assertEqual(p.pushes, 2)
                self.assertTrue(p.follow and p.burst)
                self.assertEqual(p.t, START + n * HOUR)
                self.assertEqual(p.level, 113 if d > 0 else 107)
                self.assertAlmostEqual(p.entry, 117.01 if d > 0 else 102.99)
                self.assertGreater(p.side * (p.near - p.stop), 0)
                # A later collapse cannot delete the already observable plan.
                later = x[-1:].repeat(12, axis=0)
                later[:, 0] = p.t + np.arange(12) * 900
                later[:, 1:5] = [100, 138, 82, 99]
                self.assertEqual(propose(np.vstack([x, later]), d)[0], p)
                self.assertFalse(propose(x[:-1], d))

    def test_no_future_leaders(self):
        x = history()
        self.assertFalse(propose(x, day=START + DAY))
        self.assertFalse(propose(x, rank=4))
        self.assertFalse(propose(x[1:]))
        self.assertFalse(propose(np.delete(x, 123, axis=0)))
        x[-2, 5] = 0
        self.assertFalse(propose(x))

    def test_last_close_only_is_insufficient(self):
        x = history()
        x[-2, 4] = 113
        (p,) = propose(x)
        self.assertTrue(p.burst)
        self.assertFalse(p.follow)
        self.assertTrue(p.valid("burst"))
        self.assertFalse(p.valid("follow"))

    def test_early_phase_and_duplicate_suppression(self):
        x = history()
        x[16 * (120 - 18 + 10), 2] = 105
        (p,) = propose(x)
        self.assertEqual(p.pushes, 1)
        q = replace(p, t=START + FOUR, hours=4, pushes=2)
        for arm in ARMS:
            z = choose([p, q], arm)
            self.assertEqual(z, [p if arm in ("blend", "launch") else q])
        u = plan()
        z = choose([u, q], "tight")
        self.assertEqual(z[0].stop, u.near)
        self.assertTrue(u.stop < u.near)
        self.assertEqual(choose([u, q], "guard"), [q])

    def test_earlier_without_late_candle(self):
        p = plan()
        self.assertEqual(choose([p], "follow"), [p])
        self.assertFalse(choose([p], "clock"))

    def test_minimum_stop_width(self):
        for d in (1, -1):
            x = history(d)
            flat = [116.2, 116.6, 116.1, 116.3]
            if d < 0:
                flat = 220 - np.array(flat)[[0, 2, 1, 3]]
            x[-12:-4, 1:5] = flat
            x[-4:, 1:5] = np.array(
                [
                    [116.15, 116.3, 116.05, 116.2],
                    [116.2, 116.5, 116.1, 116.4],
                    [116.4, 116.6, 116.3, 116.5],
                    [116.5, 117, 116.45, 116.98],
                ]
            )
            if d < 0:
                x[-4:, 1:5] = 220 - x[-4:, [1, 3, 2, 4]]
            # The old wider stop is still required for eligibility.
            x[-13, 2 if d < 0 else 3] = 125 if d < 0 else 95
            (p,) = propose(x, d)
            self.assertGreaterEqual(d * (p.entry - p.near), 0.012 * p.entry - 1e-10)
            self.assertLess(d * (p.entry - p.near), 0.012 * p.entry + 0.010001)
            self.assertGreaterEqual(d * (p.near - p.stop), 0)


def replay(last, delay=0):
    p = plan()
    records = np.array(
        [
            [p.t + i * 900, 110.0, 118.0 if i == last else 111.0, 108.0, 110.0, 1]
            for i in range(40)
        ]
    )
    return simulate(
        [p],
        {p.s: (records, [])},
        {p.s: SPEC},
        {p.s: {}},
        "follow",
        p.t,
        p.t + 10 * HOUR,
        {"delay": delay},
    )


class Expiry(unittest.TestCase):
    def test_exact_deadline(self):
        for delay in (0, 900):
            for hit in (32, 33):
                b = replay(hit, delay)
                self.assertFalse(b.trades)
                self.assertEqual(b.log[-1]["t"], plan().t + 8 * HOUR)
                self.assertEqual(b.reasons["expiry"], 1)
            b = replay(31, delay)
            self.assertEqual(b.trades[0]["start"], plan().t + 31 * 900)

    def test_delay_does_not_fill_a_crossed_trigger(self):
        self.assertFalse(replay(0, 900).trades)
        self.assertEqual(replay(0, 0).trades[0]["start"], plan().t)

    def test_touch_worst_case(self):
        for d in (1, -1):
            p = plan(d)
            h = Position(p, Waiting(), 0.01, (100, 0.1, 1.0, 10))
            h.step(p.t, np.array([p.t, 110.0, 132, 90, 110.0, 2]), 0.1)
            self.assertEqual(h.tag, "stop")
            self.assertLess(h.cash, 0)
            self.assertFalse(h.be or h.tp or h.part)


class DefensiveExit(unittest.TestCase):
    @staticmethod
    def init(action, d=1, slip=0, low=112, active=True, bar=900):
        from early83_defense import Defense, Protected, validate

        validate()
        p = plan(d, 3)
        h = Protected(
            p,
            Defense(route="either", action=action, slip=slip, bar=bar),
            0.01,
            (100, 0.1, 1.0, 11),
        )

        def step(i, o, c, volume=1, rate=0):
            t = p.t + bar * i
            hi = max(o, c) + 1
            lo = min(o, c) - 1
            a = [o, hi, lo, c] if d == 1 else [220 - o, 220 - lo, 220 - hi, 220 - c]
            h.step(t, np.array([t, *a, volume]), rate)

        step(0, 116, 117.6)
        end = 3600 // bar
        for i in range(1, end - 1):
            step(i, 116, 116)
        step(end - 1, 116, low, int(active))
        return h, step

    def test_reduce_only_on_next_open(self):
        for d in (1, -1):
            h, step = self.init("half", d, 5)
            self.assertEqual(h.requested, h.p.t + HOUR)
            self.assertEqual(h.q, h.u)
            step(4, 111.5, 111.8, 0)
            self.assertFalse(h.part)
            step(5, 111.5, 113, 1, 0.01)
            self.assertAlmostEqual(h.carry, 0.01 * d * h.u * (112 if d == 1 else 108))
            self.assertAlmostEqual(h.q, h.u / 2)
            self.assertAlmostEqual(
                h.partial, (111.5 if d == 1 else 108.5) * (1 - d * 0.0005)
            )
            self.assertEqual(h.part, h.p.t + 5400)

    def test_open_beyond_stop(self):
        for action in ("all", "half"):
            for d in (1, -1):
                h, step = self.init(action, d)
                step(4, 90, 92)
                self.assertEqual(h.tag, "gap_stop")
                self.assertFalse(h.trim)
                self.assertEqual(h.x, 90 if d == 1 else 130)

    def test_no_defense(self):
        for action in ("all", "half", "second"):
            for kwargs in ({"active": False}, {"low": 115}):
                h, step = self.init(action, **kwargs)
                step(4, 111, 111)
                self.assertFalse(h.failure_at or h.requested or h.trim)

    def test_second_confirmation(self):
        for d in (1, -1):
            for c in (112, 115):
                h, step = self.init("second", d)
                self.assertFalse(h.requested)
                step(4, 111, c)
                self.assertFalse(h.part)
                self.assertEqual(bool(h.requested), c < 113)
                step(5, c, 112)
                self.assertEqual(bool(h.part), c < 113)

    def test_missing_minute(self):
        for ok in (False, True):
            h, step = self.init("second", bar=60)
            for i in range(60, 75):
                step(i, 111, 112, int(i != 61 or ok))
            self.assertEqual(bool(h.requested), ok)

    def test_ordinary_defense_never_stacks(self):
        for action in ("all", "half", "second"):
            h, step = self.init(action, low=105)
            self.assertTrue(h.initial_cut)
            step(4, 105, 105)
            if action == "all":
                self.assertEqual(h.tag, "crossed")
                self.assertFalse(h.trim)
            else:
                self.assertEqual(h.q, h.u / 2)
                self.assertEqual(h.trim, "defense")
                self.assertFalse(h.requested)
