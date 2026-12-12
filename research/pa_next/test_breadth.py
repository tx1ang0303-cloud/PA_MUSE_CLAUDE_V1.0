import unittest
from dataclasses import replace

import numpy as np

from account import choose, run
from breadth import Context, contexts, limit, limits, votes
from calendar_study import ASOF, CUT, START, grade, merged
from december import validate
from test_allocation import T, position, request
from test_minute import SPEC


def market(n=22):
    p = np.arange(n * 16) * 0.005 + 100.0
    return np.column_stack(
        (np.arange(n * 16) * 900 + 14400, p, p + 0.01, p - 0.01, p, np.ones(len(p)))
    )


class CountTests(unittest.TestCase):
    def test_decimal_midpoint_is_a_tie(self):
        x = market()
        x[:, 1:5] = [0.15, 0.2, 0.1, 0.15]
        self.assertEqual([r[1] for r in votes(x, "ABC", "crypto")], [0] * 4)

    def test_inverse_benchmark_and_unrelated_exposure(self):
        inverse = request("SOXS", market="stock", side=-1).plan
        vol = request("UVXY", market="stock", side=1).plan
        bias = {(T, "stock"): Context(T, "stock", 15, 11, 4, 12, 3)}
        rules = limits([inverse, vol], bias, "primary")
        self.assertEqual(rules[(T, "stock", 1)], 5)
        self.assertEqual(rules[(T, "other", 1)], 0)
        self.assertEqual(inverse.side, -1)

    def test_mixed_inverse_trades_share_economic_exposure(self):
        block = [
            request(s, market="stock", side=d).plan
            for s, d in (("SQQQ", -1), ("AAPL", 1), ("TSLA", 1))
        ]
        spec = {p.symbol: SPEC for p in block}
        _, d, _, n = run(
            block, spec, lambda p: None, side_limits=limits(block, {}, "static")
        )
        self.assertEqual(len(d), 2)
        self.assertEqual(n["direction_full"], 1)

    def test_boundary_and_ties(self):
        b = Context(T, "crypto", 12, 8, 4, 7, 5)
        self.assertEqual(b.state(), 1)
        self.assertEqual(replace(b, advancing=6).state(), 0)
        self.assertEqual(replace(b, above=7).state(), 0)
        self.assertEqual(Context(T, "stock", 12, 4, 8, 5, 7).state(), -1)
        self.assertIsNone(Context(T, "stock", 11, 10, 1, 10, 1).state())
        with self.assertRaises(ValueError):
            replace(b, below=5).state()

    def test_prefix_cannot_change(self):
        x = market()
        first = list(votes(x[:-16], "BTC", "crypto"))
        x[-16:, 1:5] = 1
        self.assertEqual(first, list(votes(x, "BTC", "crypto"))[:-1])
        self.assertEqual(first[-1][1:], (1, 1))
        self.assertEqual(len(first), 3)

    def test_zero_volume_and_missing(self):
        x = market()
        x[-16:, 5] = 0
        t = x[-1, 0] + 900
        self.assertNotIn(t, [r[0] for r in votes(x, "BTC", "crypto")])
        self.assertFalse(list(votes(np.delete(x, 100, axis=0), "BTC", "crypto")))

    def test_heldout_not_counted(self):
        x = market()
        items = [
            ("ABC", "crypto", False, x),
            ("ZZZ", "crypto", True, x),
            ("SQQQ", "crypto", False, x),
        ]
        c = contexts(items)
        self.assertTrue(c)
        self.assertTrue(all(v.count == 1 for v in c.values()))
        with self.assertRaises(ValueError):
            contexts(items + items)

    def test_policy_table(self):
        for d in (1, -1):
            self.assertEqual(
                [limit("primary", d, j) for j in [None, -d, 0, d]], [0, 0, 2, 5]
            )
            self.assertEqual(
                [limit("dynamic", d, j) for j in [None, -d, 0, d]], [0, 2, 2, 5]
            )
            self.assertEqual(
                [limit("neutral", d, j) for j in [None, -d, 0, d]], [0, 5, 2, 5]
            )
            self.assertEqual(
                [limit("filter", d, j) for j in [None, -d, 0, d]], [0, 0, 5, 5]
            )
        with self.assertRaises(ValueError):
            limit("bad", 1, 1)

    def test_time_mismatch(self):
        p = request().plan
        with self.assertRaises(ValueError):
            limits(
                [p],
                {(T, "crypto"): Context(T - 900, "crypto", 12, 8, 4, 7, 5)},
                "primary",
            )


class Slots(unittest.TestCase):
    def setUp(self):
        self.plans = [
            request(s).plan for s in ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
        ]
        self.meta = {p.symbol: SPEC for p in self.plans}

    def test_six_share_two(self):
        caps = {(T, "crypto", 1): 2}
        rows, decisions, _, counter = run(
            self.plans, self.meta, lambda p: None, side_limits=caps
        )
        self.assertEqual(
            (len(rows), len(decisions), counter["direction_full"]), (0, 2, 4)
        )

    def test_manual_and_missing(self):
        work, _, _, _ = choose(
            T,
            self.plans,
            [position("ZZZ")],
            500,
            self.meta,
            "batch",
            side_limits={(T, "crypto", 1): 2},
        )
        self.assertEqual(len(work), 1)
        with self.assertRaises(ValueError):
            run(self.plans, self.meta, lambda p: None, side_limits={})
        with self.assertRaises(ValueError):
            run(
                self.plans,
                self.meta,
                lambda p: None,
                "replace",
                side_limits={(T, "crypto", 1): 2},
            )

    def test_separate_sides_and_stocks_share_five(self):
        group = (
            self.plans[:3]
            + [request(s, side=-1).plan for s in ("DDD", "EEE")]
            + [request("FFF", market="stock").plan]
        )
        cap = {(T, "crypto", 1): 2, (T, "crypto", -1): 2, (T, "stock", 1): 2}
        _, decisions, _, counter = run(
            group, self.meta, lambda p: None, side_limits=cap
        )
        self.assertEqual(len(decisions), 5)
        self.assertEqual(counter["peak_slots"], 5)

    def test_old_positions_remain_when_cap_falls(self):
        first = self.plans[:4]
        x = self.plans[4]
        future = replace(
            x,
            end=T + 900,
            expiry=T + 1800,
            decision_time=T + 900,
            key=x.key.replace(str(T), str(T + 900)),
        )

        def event(p):
            return dict(exit_end=T + 2700, net_r=1.0, stress_r=0.95)

        rows, _, _, count = run(
            [*first, future],
            self.meta,
            event,
            side_limits={(T, "crypto", 1): 5, (T + 900, "crypto", 1): 2},
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual(count["direction_full"], 1)


class NewCalendar(unittest.TestCase):
    def test_validate(self):
        a = np.array([[60, 10, 12, 9, 10, 0], [120, 8, 8, 7, 8, 10]], dtype=float)
        validate(a, 60, 60, 180)
        for bad in [a[:1], a[::-1], np.array([a[0], a[0]])]:
            with self.assertRaises(ValueError):
                validate(bad, 60, 60, 180)
        with self.assertRaises(ValueError):
            validate(np.array([[60.0, 0.0], [36060.0, 0.0]]), 0, 60, 40000)

    def test_join_windows(self):
        self.assertEqual(
            merged([(2, 5), (3, 9), (1, 2), (7, 7), (11, 12)]), [(1, 9), (11, 12)]
        )
        self.assertLess(ASOF, START)
        with self.assertRaises(ValueError):
            grade(None, replace(request().plan, end=CUT), ())
