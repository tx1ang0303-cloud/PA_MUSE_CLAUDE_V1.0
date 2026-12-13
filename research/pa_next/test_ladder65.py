"""PA65 boundary cases. All synthetic, no credentials or network."""

import unittest
from decimal import Decimal as D
from types import SimpleNamespace

import numpy as np

from ladder65_check import multiply, payoff
from ladder65_geometry import bracket, history, manifest, proxy, summarize
from ladder65_study import allow, priority, stats


def plan(d=1):
    return SimpleNamespace(
        entry=100, stop=100 - d * 2, partial=100 + d * 3, target=100 + d * 7, side=d
    )


def bars(n=4):
    return np.array([[i * 900, 100, 100, 100, 100, 1] for i in range(n)], dtype=float)


def ticket(q):
    return {
        "stop": str(q.stop),
        "entry": str(q.fill),
        "one": str(q.first),
        "two": str(q.last),
        "flat": str(q.flat),
    }


def sample(outcome, first=1, cont=0):
    return {
        "net": outcome,
        "first": first,
        "second": 0,
        "continuation": cont if first else None,
        "why": "end",
    }


class Geometry(unittest.TestCase):
    def setUp(self):
        self.p = plan()
        self.q = bracket(self.p, 0.01)
        self.x = bars()

    def test_frozen(self):
        manifest()

    def test_tick(self):
        for d in [1, -1]:
            q = bracket(plan(d), 0.03)
            self.assertGreaterEqual(q.cash(q.flat, True), 0)
            self.assertLess(q.cash(q.flat - d * D(".03"), True), 0)
            self.assertTrue(0 <= d * (100 * (1 + d * 0.0005) - float(q.fill)) < 0.03)

    def test_side(self):
        self.assertRaises(ValueError, bracket, plan(True), 0.1)

    def test_level(self):
        self.p.partial = 107
        self.assertRaises(ValueError, bracket, self.p, 0.01)

    def test_tick_invalid(self):
        self.assertRaises(ValueError, bracket, self.p, 0)

    def test_no_room(self):
        self.p.partial = 100.03
        self.assertRaises(ValueError, bracket, self.p, 0.01)

    def test_tie(self):
        self.x[0, 2:4] = 108, 98
        row = proxy(self.q, self.x)
        self.assertEqual((row["first"], row["second"], row["net"]), (0, 0, -1))

    def test_short(self):
        self.x[0, 3] = 93
        q = bracket(plan(-1), 0.01)
        row = proxy(q, self.x)
        self.assertEqual((row["first"], row["second"], row["why"]), (1, 1, "target"))
        self.assertAlmostEqual(
            row["net"], float((q.cash(q.first) + q.cash(q.last)) / (2 * q.risk))
        )

    def test_flat_next_only(self):
        self.x[0, 2:4] = 103, 99
        self.x[1:, 1:5] = [103, 107, 102, 105]
        self.assertEqual(proxy(self.q, self.x)["second"], 1)

    def test_lock_stop_tie(self):
        self.x[0, 2] = 103
        self.x[1, 1:5] = [103, 107, 99, 105]
        result = proxy(self.q, self.x)
        self.assertEqual(result["why"], "stop")
        self.assertLess(result["continuation"], 0)
        self.assertGreater(result["net"], 0)

    def test_long_gap_after(self):
        self.x[0, 2] = 103
        self.x[1, 1:5] = 90
        row = proxy(self.q, self.x)
        self.assertEqual(row["why"], "gap")
        self.assertLess(row["net"], -1)

    def test_short_gap(self):
        self.x[1, 1:5] = 103
        row = proxy(bracket(plan(-1), 0.01), self.x)
        self.assertEqual(row["why"], "gap")
        self.assertLess(row["net"], -1)

    def test_rebase(self):
        self.x[3, 2] = 103
        old = proxy(self.q, self.x)
        self.x[:, 1:5] *= 0.125
        self.assertEqual(proxy(self.q, self.x), old)

    def test_no_movement_costs_money(self):
        row = proxy(self.q, self.x)
        self.assertEqual(row["why"], "end")
        self.assertLess(row["net"], 0)
        self.assertIsNone(row["continuation"])

    def test_bad_volume(self):
        self.x[1, 5] = 0
        self.assertRaises(ValueError, proxy, self.q, self.x)

    def test_short_history(self):
        self.assertRaises(ValueError, proxy, self.q, self.x[:3])

    def test_independent_both(self):
        rng = np.random.default_rng(6541)
        for d in (-1, 1):
            p = plan(d)
            q = bracket(p, 0.01)
            for _ in range(200):
                x = bars(8)
                op = 100 + np.cumsum(rng.integers(-3, 4, size=8))
                x[:, 1:5] = np.column_stack(
                    [op, op + rng.integers(0, 6, 8), op - rng.integers(0, 6, 8), op]
                )
                r = proxy(q, x)
                a, b, m, n, c = payoff(p, ticket(q), x)
                self.assertEqual((r["first"], r["second"], r["why"]), (a, b, m))
                self.assertAlmostEqual(r["net"], n)
                if a:
                    self.assertAlmostEqual(r["continuation"], c)


class Clock(unittest.TestCase):
    def setUp(self):
        self.x = bars(26)
        self.c = {86400: (86400 + 23400, [(0, 23400)])}

    def read(self, t=4500):
        return list(history(86400, 86400 + t, self.c, self.x))

    def test_order(self):
        x = self.read()[0][2]
        self.assertEqual((x[0, 0], len(x), x[-1, 0]), (4500, 20, 21600))

    def test_min_bars(self):
        self.assertEqual(len(self.read(18900)[0][2]), 4)

    def test_late(self):
        self.assertRaises(ValueError, self.read, 19800)

    def test_off_clock(self):
        self.assertRaises(ValueError, self.read, 4600)

    def test_missing(self):
        self.x = self.x[:-1]
        self.assertFalse(self.read())

    def test_duplicate(self):
        self.x[0] = self.x[1]
        self.assertRaises(ValueError, self.read)

    def test_no_trade(self):
        self.x[2, 5] = 0
        self.assertFalse(self.read())

    def test_future_forbidden(self):
        self.c[86400][1].append((86400, 109800))
        self.assertRaises(ValueError, self.read)

    def test_shortened(self):
        self.c[86400][1][0] = (0, 12600)
        self.assertFalse(self.read(9000))


class Selection(unittest.TestCase):
    def setUp(self):
        self.q = bracket(plan(), 0.01)
        self.row = {
            "key": "k",
            "stamp": 900,
            "n": 15,
            "pattern": 1,
            "either": 1,
            "quintile": 0,
            "path": 1,
            "rank": 1,
            "pressure": 50,
            "risk": 1,
            "stops": 5,
            "trimmed": 0.02,
        }

    def calc(self, x):
        return summarize(self.q, 5, x)

    def test_trim(self):
        s = self.calc([sample(2)] + [sample(-0.01)] * 14)
        self.assertEqual((s["room"], s["path"], s["durable"]), (1, 1, 0))

    def test_trim_no_extreme(self):
        self.assertEqual(self.calc([sample(0.2)] * 15)["durable"], 1)

    def test_insufficient(self):
        self.assertEqual(self.calc([sample(3)] * 14)["room"], 0)

    def test_too_many(self):
        self.assertRaises(ValueError, self.calc, [sample(0.1)] * 21)

    def test_no_nans(self):
        self.assertRaises(ValueError, self.calc, [sample(np.nan)] * 20)

    def test_edge(self):
        s = self.calc([sample(0.5)] * 5 + [sample(-0.5, 0)] * 10)
        self.assertTrue(s["weak"] and s["unsure"])

    def test_rare(self):
        s = self.calc([sample(0.5, 1, 1)] * 4 + [sample(-0.5, 0)] * 11)
        self.assertTrue(not s["weak"] and s["unsure"])

    def test_positive_edge(self):
        s = self.calc([sample(0.5, 1, 0.01)] * 15)
        self.assertTrue(not s["weak"] and not s["unsure"])

    def test_join(self):
        self.assertRaises(
            ValueError, allow, self.row, dict(self.row, stamp=901), "path"
        )

    def test_combine(self):
        self.assertTrue(allow(self.row, self.row, "vote"))
        self.assertFalse(allow(self.row, self.row, "rank"))

    def test_preference(self):
        self.assertLess(priority(self.row), priority(dict(self.row, pressure=100)))

    def test_nan_priority(self):
        self.assertRaises(ValueError, priority, dict(self.row, trimmed=float("nan")))

    def test_no_offsets(self):
        def account(values):
            return SimpleNamespace(
                tx={i: {"net": v, "giveback": 0} for i, v in enumerate(values)},
                v={"net": sum(values)},
            )

        r = stats(account([-2, 3]), account([-1, 1]))
        self.assertEqual((r["shift"], r["larger"], r["lost"]), (1, 1, 1))

    def test_size(self):
        orig = {"x": (900, 0.07, 0.1)}
        self.assertEqual(multiply(orig, 3), {"x": (900, 0.21, 0.3)})
        self.assertEqual(orig["x"][2], 0.1)
        self.assertEqual(multiply({}, 10), {})

    def test_bad_scale(self):
        for x in [True, 0.5, 0, -1, 25]:
            self.assertRaises(ValueError, multiply, {}, x)
