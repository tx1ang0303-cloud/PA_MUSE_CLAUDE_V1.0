"""Adversarial unit tests for the PA signal, causal admission and cash limits."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from edge_budget import shock_rate
from signal_inputs import choose, reversal
from signal_review import valid
from signal_shape import check
from signal_study import Fifth, fixed_periods, impact, shared_limit
from test_timing import T, example
from wave_pool import calendar


def fixture(d=1):
    p = example(d)[0]
    prior = np.array([T - 900, 100, 101, 99, 99.5, 500, 41, 0], float)
    bar = np.array([T, 100, 102.99, 98.01, 102.4, 500, 42, 0], float)
    if d < 0:
        for row in (prior, bar):
            row[1:5] = 200 - row[[1, 3, 2, 4]]
    minutes = np.array([[T + (i - 15) * 60, *bar[1:5], 50] for i in range(15)])
    return p, prior, bar, minutes


class SignalCases(unittest.TestCase):
    def test_mark_at_month_end_and_incomplete_coverage(self):
        _, start, end, later, after = calendar("all")[:5]
        clock = np.array([start, end - 60, end, end + 60, after])
        nav = np.array([500.0, 503.0, 502.0, 498.0, 498.0])
        fills = [
            {
                "entry_time": end - 120,
                "exit_end": end + 60,
                "market": "stock",
                "net": -2.0,
            },
            {"entry_time": end, "exit_end": end + 60, "market": "crypto", "net": 0.0},
        ]
        m, q = fixed_periods({}, start, fills, clock, nav)
        self.assertEqual(
            (m["net"], m["dd"], m["open_count"], m["n"], m["stock"], m["days_missing"]),
            (2, 1, 1, 1, 1, 0),
        )
        self.assertEqual(
            (q["net"], q["dd"], q["open_count"], q["n"], q["days_missing"]),
            (-2, 5, 0, 2, 7),
        )
        self.assertLess(later, after)

    def test_last_month_does_not_extend_sample(self):
        start = calendar("all")[-1]
        rows = list(fixed_periods({}, start, [], np.array([start]), np.array([500.0])))
        self.assertEqual(
            [(r["end"], r["n"], r["net"]) for r in rows], [("2026-12-01", 0, 0.0)]
        )

    def test_both_sides(self):
        for d in (-1, 1):
            p, a, b, m = fixture(d)
            self.assertTrue(valid(p, a, b))
            self.assertEqual(check(p, "hold", a, b, m, owner="system"), "eligible")
            self.assertEqual(check(p, "counter", a, b, m, owner="system"), "counter")
            with self.assertRaises(ValueError):
                check(p, "fade", a, b, m, owner="manual")

    def test_clock(self):
        p, a, b, m = fixture()
        for n in (m[:-1], m[::-1], np.vstack([m, m[-1]])):
            with self.assertRaises(ValueError):
                check(p, "fade", a, b, n, owner="system")
        b[0] += 900
        with self.assertRaises(ValueError):
            check(p, "hold", a, b, m, owner="system")

    def test_inactive_or_bad_tape(self):
        p, a, b, m = fixture()
        m[3, 5] = 0
        self.assertEqual(check(p, "fade", a, b, m, owner="system"), "inactive")
        m[3, 5] = 1
        m[-1, 4] -= 0.1
        self.assertEqual(check(p, "fade", a, b, m, owner="system"), "conflict")
        m[-1, 3] = np.nan
        with self.assertRaises(ValueError):
            check(p, "hold", a, b, m, owner="system")

    def test_weak_close_and_overlap(self):
        p, a, b, m = fixture()
        a[2] = 105
        self.assertEqual(check(p, "hold", a, b, m, owner="system"), "overlap")
        b[4] = 101
        m[:, 4] = 101
        self.assertEqual(check(p, "fade", a, b, m, owner="system"), "quartile")

    def test_fees_and_room(self):
        p, a, b, m = fixture()
        p = replace(p, partial=106.1)
        self.assertFalse(valid(p, a, b))
        self.assertEqual(check(p, "fade", a, b, m, owner="system"), "payoff")

    def test_future_mutations_do_not_matter(self):
        p, a, _b, m = fixture()
        previous = np.array([[T + (i - 30) * 60, *a[1:5], 50] for i in range(15)])
        before = np.vstack([previous, m])
        later = m.copy()
        later[:, 0] += 900
        later[:, 1:5] = 5000
        self.assertEqual(reversal(p, before), "eligible")
        self.assertEqual(reversal(p, np.vstack((before, later))), "eligible")
        with self.assertRaises(ValueError):
            reversal(p, before[1:])

    def test_independent_signed_check(self):
        rng = np.random.default_rng(440)
        outcomes = set()
        for d in (-1, 1):
            p, a, b, m = fixture(d)
            for _ in range(400):
                a[2] = rng.uniform(101.1, 106.0)
                a[3] = rng.integers(94, 99)
                b[1], b[4] = rng.uniform(b[3], b[2], size=2)
                m[:, 1:5] = b[1:5]
                reason = check(p, "fade", a, b, m, owner="system")
                outcomes.add(reason)
                self.assertEqual(reason == "eligible", valid(p, a, b))
        self.assertIn("eligible", outcomes)
        self.assertIn("overlap", outcomes)

    def test_earlier_decision_suppresses_later_intent(self):
        a = {
            "symbol": "ABC",
            "parent": "ref",
            "end": 9000,
            "parent_time": 9000,
            "market": "crypto",
        }
        b = dict(a, end=10800)
        self.assertEqual(choose([b], [a], "blend"), ([], [a]))
        self.assertEqual(choose([b], [a], "stock_plus"), ([b], []))
        self.assertEqual(choose([b], [a], "direct"), ([], [a]))
        self.assertEqual(choose([b], [a], "reference"), ([b], []))
        # Losing a same-clock tie must not suppress a later eligible reversal.
        z = dict(a, parent="other", parent_time=7200)
        self.assertEqual(choose([b, z], [a], "blend"), ([z, b], []))

    def test_shared_budget_never_restores_an_absent_slot(self):
        p = example()[0]
        self.assertEqual(shared_limit(p, 0.0, (T, 40.0, 1.0)), 0.0)
        self.assertEqual(shared_limit(p, 20.0, None), 0.0)
        self.assertEqual(shared_limit(p, 12.0, (T, 25.0, 5.0)), 12.0)
        self.assertAlmostEqual(shared_limit(p, 25.0, (T, 12.0, 3.0)), 12.0)
        with self.assertRaises(ValueError):
            shared_limit(p, 25.0, (T + 60, 20.0, 3.0))

    def test_fifth_binds_after_cash_peak(self):
        p = example()[0]
        a = Fifth()
        a.settled(T - 900, 504.0)
        a.settled(T - 60, 503.0)
        k = a.restrict(T, [p], [], {p.key: 90.0}, 503.0)
        self.assertAlmostEqual(k[p.key] * shock_rate(p, 0.02), 0.2)
        self.assertEqual(a.floor(), 502.0)
        held = SimpleNamespace(
            owner="system",
            request=SimpleNamespace(plan=p),
            margin=0.95 / shock_rate(p, 0.02),
        )
        r = a.restrict(T + 60, [p], [held], {p.key: 90.0}, 503.0)
        self.assertAlmostEqual(r[p.key] * shock_rate(p, 0.02), 0.01)

    def test_actor_losses_and_missed_profits(self):
        self.assertEqual(impact({"a": 1.0, "b": -1.0}, {"a": 0.1, "b": -0.5}), 0)
        self.assertEqual(
            impact({"a": 1.0, "b": -1.0}, {"a": -0.1, "b": -1.5, "c": -1.0}), 3
        )
