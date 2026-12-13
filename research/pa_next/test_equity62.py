"""Temporal, fee accounting, and quantity cap regressions."""

import unittest
from types import SimpleNamespace

from equity_check import refit
from equity_fit import YEAR, classify, fit_one, label, train_set
from equity_guard import EquityGuard, lock
from equity_paths import changes, extension
from equity_study import select
from minute import walk
from recent_inputs import SHIFT
from room_features import FEATURES
from test_cushion56 import close


class History(unittest.TestCase):
    def setUp(self):
        self.t = SHIFT
        self.a = dict(
            key="a",
            stamp=SHIFT - YEAR,
            settled=SHIFT - 1,
            rank=12,
            n=15,
            dead=0,
            base=0.25,
            net_r=0.1,
            **{k: 0.0 for k in FEATURES},
        )

    def test_protocol(self):
        extension()

    def test_window(self):
        a = self.a
        rows = [
            a,
            dict(a, key="b", stamp=a["stamp"] - 1),
            dict(a, key="c", settled=SHIFT),
        ]
        self.assertEqual(fit_one(rows, self.t, "annual")[0]["count"], 1)
        self.assertEqual(fit_one(rows, self.t, "stress")[0]["count"], 2)

    def test_not_settled(self):
        r = dict(self.a, settled=SHIFT)
        self.assertEqual(fit_one([r], SHIFT, "both")[0]["count"], 0)

    def test_short_history(self):
        self.assertEqual(classify({"n": 14}, {}, None)[2], "history")
        self.assertEqual(classify({"n": 15}, {}, None)[2], "training")

    def test_no_fallback(self):
        a = [dict(self.a, key=str(i)) for i in range(99)]
        self.assertIsNone(fit_one(a, self.t, "both")[1])

    def test_universe(self):
        z = [dict(self.a, rank=13), dict(self.a, n=14)]
        self.assertEqual(train_set(z, {}, {}), [])

    def test_exact_cut(self):
        with self.assertRaises(ValueError):
            train_set(
                [self.a],
                {"a": {"settled": self.a["stamp"]}},
                {"a": SimpleNamespace(end=self.a["stamp"])},
            )

    def test_unknown(self):
        with self.assertRaises(ValueError):
            fit_one([], SHIFT, "retune")
        with self.assertRaises(ValueError):
            select([], None, "history", "fresh", "primary")

    def test_parity(self):
        data = [dict(self.a, key=str(i), dead=i % 2, drive=i % 3) for i in range(100)]
        info, fn = fit_one(data, SHIFT, "both")
        row = dict(self.a, stamp=SHIFT)
        p, v, why = classify(row, info, fn)
        args = dict(row, both=int(why == "pass"), both_value=v, both_risk=p)
        m = dict(info, arm="both")
        self.assertEqual(refit(data, m, [args], {"a": row}), 1)
        with self.assertRaises(ValueError):
            refit(data, m, [dict(args, both_value=v + 0.01)], {"a": row})

    def test_no_future_effect(self):
        a = [dict(self.a, key=str(i), dead=i % 2) for i in range(100)]
        b = a + [dict(self.a, key="late", settled=SHIFT + 600, base=2)]
        self.assertEqual(
            fit_one(a, SHIFT, "standard")[0], fit_one(b, SHIFT, "standard")[0]
        )

    def test_duplicate_key(self):
        with self.assertRaises(ValueError):
            fit_one([self.a, self.a], SHIFT, "annual")

    def test_hurdles(self):
        for p, r, why in [(0.1, 0, "value"), (0.5, 1, "risk"), (0.49, 0.01, "pass")]:
            self.assertEqual(
                classify({"n": 15}, {"base_dead": 0.5}, lambda x, p=p, r=r: (p, r))[2],
                why,
            )

    def test_clip_first(self):
        for d in (1, -1):
            self.assertEqual(
                label({"net_r": 4 * d, "settled": 10, "green": 1}, 0.25)["net_r"],
                d * 0.5,
            )

    def test_units(self):
        for w in [0, float("nan"), -1, 1.1]:
            with self.assertRaises(ValueError):
                label({"net_r": 1, "settled": 10, "green": 1}, w)

    def test_account_comparison(self):
        old = SimpleNamespace(
            tx={"k": {"net": -1, "giveback": 0.03, "exit_end": 123, "final_px": 7}}
        )
        new = SimpleNamespace(
            tx={"k": {"net": -1.1, "giveback": 0.04, "exit_end": 123, "final_px": 7}}
        )
        a = changes(old, new, {}, None)
        self.assertEqual((a["larger"], a["worse"]), (1, 1))
        self.assertEqual(changes(old, SimpleNamespace(tx={}), {}, None)["removed"], 1)


def guard(mode="equity_pre", d=1):
    return EquityGuard(
        mode, SimpleNamespace(end=900, entry=100.0, side=d, partial=100 + 5 * d), 0.01
    )


class Protection(unittest.TestCase):
    def test_half_net(self):
        for side in (-1, 1):
            for carry in [-0.2, 0, 0.1]:
                m = 100 + side * 2
                x = lock(m, 100, 0.01, side, carry, 0.02)

                def net(v, side=side, carry=carry):
                    return side * (v - 100) - 0.19 - 0.0024 * v - max(0, carry) - 0.02

                self.assertGreaterEqual(net(x) + 1e-10, net(m) / 2)
                self.assertLess(net(x - side * 0.01), net(m) / 2)

    def test_not_covered(self):
        self.assertIsNone(lock(100.2, 100, 0.01, 1, 0.0, 0.0))
        self.assertIsNone(lock(100.44, 100, 0.01, 1, 0.0, 0.0))

    def test_carry(self):
        self.assertEqual(
            lock(102, 100, 0.01, 1, -100, 0), lock(102, 100, 0.01, 1, 0, 0)
        )
        self.assertIsNone(lock(98, 100, 0.01, -1, 0, 101))

    def test_invalid(self):
        for d in [0, True, 2]:
            with self.assertRaises(ValueError):
                lock(102, 100, 0.01, d, 0, 0)
        with self.assertRaises(ValueError):
            lock(102, 100, 0.01, 1, 0, -1)
        with self.assertRaises(ValueError):
            guard("equity_unknown")

    def test_old_milestone(self):
        a, b = guard("equity_mid"), guard()
        close(a, 101)
        close(b, 101)
        self.assertFalse(a.locks)
        self.assertEqual(b.locks[0][0], 960)
        close(a, 103)
        self.assertTrue(a.locks)

    def test_tight_only(self):
        for d in (1, -1):
            g = guard(d=d)
            z = close(g, 100 + 3 * d)
            after = close(g, 100 + 2 * d, stop=z)
            self.assertGreaterEqual(d * (after - z), 0)

    def test_trim_and_tp(self):
        for sold in (True, False):
            g = guard()
            close(g, 107, left=0.5, sold=sold)
            self.assertFalse(g.locks)

    def test_no_manual(self):
        with self.assertRaises(ValueError):
            walk(None, 0, 0, [], {}, "swing", owner="manual", trial="equity_pre")

    def test_skip_untraded(self):
        g = guard()
        g.bar(900, 102, 0)
        with self.assertRaises(ValueError):
            g.candle(900, 102, 102, 102, 102)
