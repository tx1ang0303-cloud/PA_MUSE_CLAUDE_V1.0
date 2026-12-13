"""Time, economic score, ranking and post-sale safety boundaries for PA64."""

import unittest
from math import inf, nan
from types import SimpleNamespace

from cohort_check import omit
from cohort_fit import scan, select, train
from cohort_guard import TRAILS, AfterTarget, level, reversal
from cohort_study import qualify, ranking
from cohort_tail import extension
from minute import walk
from recent_inputs import SHIFT
from room_features import FEATURES
from test_cushion56 import close


def train_row(**kw):
    return dict(
        dict(
            key="a",
            stamp=SHIFT - 5000,
            settled=SHIFT - 60,
            rank=5,
            n=15,
            pattern=1,
            net_r=0.1,
            dead=0,
            old_end=SHIFT - 120,
            old_net=0.15,
            old_dead=1,
            **{f: 0.0 for f in FEATURES},
        ),
        **kw,
    )


def signal(**kw):
    return dict(
        {
            "key": "k",
            "rank": 6,
            "n": 15,
            "stamp": SHIFT + 900,
            "cutoff": SHIFT,
            "pattern": 1,
            "shape": 1,
            "positive": 1,
            "either": 1,
            "quintile": 1,
            "std_value": 0.2,
            "matched_value": 0.4,
            "std_risk": 0.4,
            "matched_risk": 0.3,
            "ratio": 0.5,
        },
        **kw,
    )


class Forecast(unittest.TestCase):
    def test_manifest(self):
        extension()

    def test_shape_only(self):
        s = [train_row(), train_row(key="b", pattern=0)]
        self.assertEqual(train(s, SHIFT, "matched")[0]["count"], 1)
        self.assertEqual(train(s, SHIFT, "std")[0]["count"], 2)

    def test_cutoff_equals_settled(self):
        s = [train_row(settled=SHIFT)]
        self.assertEqual(train(s, SHIFT, "old")[0]["count"], 1)
        self.assertEqual(train(s, SHIFT, "matched")[0]["count"], 0)

    def test_old_not_closed(self):
        s = [train_row(old_end=SHIFT + 1)]
        self.assertEqual(train(s, SHIFT, "old")[0]["count"], 0)
        self.assertEqual(train(s, SHIFT, "std")[0]["count"], 1)

    def test_unfit(self):
        rows = [train_row(key=str(i)) for i in range(99)]
        self.assertIsNone(train(rows, SHIFT, "matched")[1])

    def test_training_pool(self):
        s = [train_row(rank=13), train_row(key="b", n=14)]
        self.assertEqual(train(s, SHIFT, "old")[0]["count"], 0)

    def test_future_not_in_fit(self):
        rows = [train_row(key=str(i)) for i in range(100)]
        fn = train(rows + [train_row(net_r=2.0, settled=SHIFT + 10)], SHIFT, "matched")[
            1
        ]
        self.assertAlmostEqual(fn(dict(rows[0], stamp=SHIFT + 900))[1], 0.1)

    def test_positive_gate(self):
        self.assertEqual(
            select(True, False, 0.0, -0.2),
            {"dual": 0, "current": 0, "positive": 0, "quintile": 1, "either": 1},
        )

    def test_bad_flags(self):
        with self.assertRaises(ValueError):
            select(1, True, 0.2, 0.0)

    def test_missing_score(self):
        with self.assertRaises(ValueError):
            select(False, True, None, None)

    def test_rank_exact(self):
        self.assertTrue(select(False, False, -0.1, -0.1)["quintile"])

    def test_shape_without_coverage(self):
        self.assertEqual(
            scan({"base_dead": 0.25}, lambda r: (0.26, 0.3), signal())[2], "risk"
        )

    def test_no_history(self):
        self.assertEqual(scan({}, None, signal(n=14))[2], "history")

    def test_no_nan(self):
        for risk, value in [(nan, 0.1), (0.3, inf), (-0.01, 0.1), (1.1, 0.1)]:
            with self.assertRaises(ValueError):
                scan({}, lambda r, risk=risk, value=value: (risk, value), signal())

    def test_model_unknown(self):
        with self.assertRaises(ValueError):
            train([], SHIFT, "new")


class Order(unittest.TestCase):
    def test_per_stress(self):
        self.assertLess(
            ranking(signal(ratio=0.8), "positive"),
            ranking(signal(std_value=0.3, ratio=0.1), "positive"),
        )

    def test_risk_tie(self):
        self.assertLess(
            ranking(signal(matched_risk=0.2), "shape"), ranking(signal(), "shape")
        )

    def test_liquidity_tie(self):
        self.assertLess(ranking(signal(rank=1), "shape"), ranking(signal(), "shape"))

    def test_key_tie(self):
        self.assertLess(ranking(signal(key="a"), "shape"), ranking(signal(), "shape"))

    def test_rank_only(self):
        self.assertGreater(ranking(signal(std_value=-0.02), "quintile")[0], 0.0)

    def test_no_negative(self):
        with self.assertRaises(ValueError):
            ranking(signal(matched_value=0), "shape")

    def test_ineligible(self):
        for k, v in {
            "n": 14,
            "pattern": 0,
            "rank": 25,
            "shape": 0,
            "ratio": 0,
            "matched_value": nan,
            "matched_risk": -0.01,
            "cutoff": SHIFT + 60,
        }.items():
            with self.assertRaises(ValueError):
                ranking(signal(**{k: v}), "shape")

    def test_recent(self):
        plans = [
            SimpleNamespace(key="k", end=SHIFT - 60),
            SimpleNamespace(key="v", end=SHIFT),
        ]
        rows = {"k": signal(), "v": signal(key="v", rank=13)}
        self.assertEqual(qualify(plans, rows, SHIFT, "main", "shape"), [])
        self.assertEqual(qualify(plans, rows, SHIFT, "wide", "shape"), plans[1:])

    def test_symbol_omission(self):
        plans = [SimpleNamespace(key=k, symbol="S") for k in ("a", "b")]
        tests = list(omit(plans, {"a": {"symbol": "S", "net": 0.2}}))
        self.assertEqual(tests[-1], ("symbol", "S", {"a", "b"}))


def make(mode, d=1):
    return AfterTarget(
        mode, SimpleNamespace(end=900, entry=100.0, side=d, partial=100 + d * 5), 0.01
    )


class Trail(unittest.TestCase):
    def test_manual_forbidden(self):
        for mode in TRAILS:
            with self.assertRaises(ValueError):
                walk(None, 0, 0.01, [], {}, "swing", owner="manual", trial=mode)

    def test_pre_target(self):
        for name in TRAILS:
            g = make(name)
            close(g, 102)
            self.assertFalse(g.edits)

    def test_trim_not_sale(self):
        g = make("cohort_close")
        close(g, 102, left=0.5)
        self.assertFalse(g.edits)

    def test_first_half(self):
        g = make("cohort_close")
        self.assertAlmostEqual(close(g, 105.0, left=0.5, sold=True), 104.99)
        self.assertEqual(g.edits[0][0], 960)

    def test_no_loosen(self):
        g = make("cohort_close")
        self.assertAlmostEqual(
            close(g, 105.0, left=0.5, sold=True, stop=104.995), 104.995
        )
        self.assertFalse(g.edits)

    def test_long_price(self):
        self.assertEqual(level(103.009, 100, 0.01, 1, 2.5, 152.5, 0, 0), 102.99)

    def test_short_price(self):
        self.assertEqual(level(96.991, 100, 0.01, -1, 2.5, 147.5, 0, 0), 97.01)

    def test_ignore_credit(self):
        self.assertIsNone(level(100, 100, 0.01, 1, 0.1, 150.1, -50, 0))

    def test_ignore_deficit(self):
        self.assertIsNone(level(101, 100, 0.01, 1, 1, 151, 0, 2))

    def test_bad_rate(self):
        for d in [True, 0, 2, -3]:
            with self.assertRaises(ValueError):
                level(100, 100, 0.01, d, 1, 151, 0, 0)

    def test_opposing_long(self):
        self.assertTrue(
            reversal((900, (101, 105, 99, 100)), 960, 1, (103, 104, 97, 98))
        )

    def test_opposing_short(self):
        self.assertTrue(
            reversal((900, (101, 105, 99, 100)), 960, -1, (103, 107, 97, 106))
        )

    def test_must_close_beyond(self):
        self.assertFalse(
            reversal((900, (101, 105, 99, 100)), 960, -1, (103, 107, 97, 105))
        )

    def test_not_consecutive(self):
        self.assertFalse(
            reversal((900, (101, 105, 99, 100)), 1020, -1, (103, 107, 97, 106))
        )

    def test_no_reversal_on_tp(self):
        g = make("cohort_reversal")
        close(g, 105, op=106, left=0.5, sold=True)
        self.assertFalse(g.edits)
        close(g, 104, op=105, left=0.5, sold=True)
        self.assertEqual(len(g.edits), 1)


if __name__ == "__main__":
    unittest.main()
