"""Boundary and causality checks for the matched-exit filter."""

import unittest
from types import SimpleNamespace

from basis_drop import winners
from basis_fit import ARMS, fit, forecast, hurdle, settled
from basis_study import compare, extension, select
from recent_inputs import SHIFT
from room_features import FEATURES


def bars(n):
    return [
        dict(
            {name: float((i % 5) / 5) for name in FEATURES},
            stamp=SHIFT - 200,
            key=str(i),
            rank=1,
            n=20,
            family="rejection",
        )
        for i in range(n)
    ]


def outcomes(n):
    return {
        str(i): {
            "first": i % 2,
            "net_r": 0.4 if i % 2 else -0.2,
            "dead": int(i % 4 == 0),
            "green": int(i % 4 != 0),
            "settled": SHIFT - 10,
        }
        for i in range(n)
    }


def row(x):
    return dict(x, stamp=SHIFT + 20)


def setup(risk=0.15, gain=0.1, prob=0.6, break_even=0.5):
    def reg(_):
        return risk, gain

    def target(_):
        return risk, prob

    base = {"base_dead": 0.2}
    fits = {a: (base, reg if a != "equation" else target) for a in ARMS[:-1]}
    return fits, {"rejection": {"threshold_p": break_even}}


class TestBasis(unittest.TestCase):
    def test_pinned(self):
        extension()

    def test_cutoff_exclusive(self):
        y = outcomes(4)
        y["2"]["settled"] = SHIFT
        y["3"]["settled"] = SHIFT + 1
        self.assertEqual([r["key"] for r in settled(bars(4), y, SHIFT)], ["0", "1"])

    def test_outside(self):
        rows = bars(3)
        rows[0]["rank"] = 13
        rows[1]["n"] = 14
        self.assertEqual(settled(rows, outcomes(3), SHIFT), [rows[2]])

    def test_insufficient(self):
        rows = bars(99)
        y = outcomes(99)
        z = forecast(row(rows[0]), fit(rows, y, y, SHIFT))
        self.assertFalse(any(z[k] for k in ARMS))

    def test_unsettled_labels_cannot_move_value(self):
        rows = bars(112)
        y = outcomes(112)
        y["111"]["settled"] = SHIFT + 1
        x = row(rows[3])
        first = forecast(x, fit(rows, y, y, SHIFT))
        y["111"].update(net_r=-10000, dead=1, first=1, green=0)
        rows[-1]["side"] = 9999
        self.assertEqual(first, forecast(x, fit(rows, y, y, SHIFT)))

    def test_unknown_future_columns(self):
        y = outcomes(102)
        rows = bars(102)
        m = fit(rows, y, y, SHIFT)
        x = row(rows[3])
        self.assertEqual(
            forecast(x, m), forecast(dict(x, net_r=-100, positive=1, net_hat=10), m)
        )

    def test_break_even(self):
        v = hurdle(bars(10), outcomes(10))
        self.assertAlmostEqual(v["threshold_p"], 1 / 3)

    def test_one_sided(self):
        self.assertIsNone(hurdle(bars(9), outcomes(9))["threshold_p"])

    def test_clipping_training_only(self):
        y = outcomes(10)
        y["1"]["net_r"] = 100.0
        self.assertAlmostEqual(hurdle(bars(10), y)["gain"], 0.72)
        self.assertEqual(y["1"]["net_r"], 100.0)

    def test_probability_tie(self):
        self.assertEqual(forecast(bars(1)[0], setup(prob=0.5))["equation"], 0)

    def test_risk_tie(self):
        z = forecast(bars(1)[0], setup(risk=0.2))
        self.assertFalse(any(z[k] for k in ARMS))

    def test_net_tie(self):
        z = forecast(bars(1)[0], setup(gain=0.0))
        self.assertTrue(z["equation"])
        self.assertFalse(z["closed"] or z["rescue"])

    def test_small_block(self):
        x = dict(bars(1)[0], n=14)
        self.assertEqual(forecast(x, setup())["current"], 0)

    def test_veto_subset(self):
        x = {
            "key": "a",
            "panel": "ny",
            "rank": 12,
            "stamp": SHIFT,
            "pattern": 1,
            "closed": 1,
            "legacy": 0,
        }
        y = dict(x, key="b", legacy=1)
        self.assertEqual(select([x, y], "ny", "recent", "closed_veto", SHIFT), {"b"})
        self.assertEqual(select([x, y], "ny", "recent", "closed", SHIFT), {"a", "b"})

    def test_recent_clock(self):
        with self.assertRaises(ValueError):
            select([], "ny", "recent", "closed", SHIFT - 1)

    def test_rank_cut(self):
        x = {
            "key": "a",
            "panel": "extra",
            "rank": 13,
            "stamp": SHIFT,
            "pattern": 1,
            "legacy": 1,
        }
        self.assertEqual(select([x], "shared", "reserve", "legacy", SHIFT), {"a"})
        self.assertFalse(select([x], "ny", "reserve", "legacy", SHIFT))
        self.assertFalse(select([x], "shared", "primary", "legacy", SHIFT))

    def test_positive_winners(self):
        tx = {str(i): {"net": n} for i, n in enumerate((-1, 0, 1, 2, 3))}
        self.assertEqual(winners(SimpleNamespace(tx=tx)), ("3", "4"))

    def test_empty(self):
        old = SimpleNamespace(tx={}, v={"net": 0})
        self.assertEqual(compare(old, old, {}, None)["larger"], 0)


if __name__ == "__main__":
    unittest.main()
