"""PA67. Causality, cost changes and account boundary tests."""

import unittest
from collections import defaultdict
from math import inf, nan
from types import SimpleNamespace as NS

from cash67_check import batches, bound
from cash67_engine import (
    Clock,
    Unsold,
    costs,
    decide,
    future_cap,
    manifest,
    room,
    serial_filter,
    simulate,
)
from cash67_study import timeline
from quota_stream import Balance
from recent_inputs import SHIFT
from test_proof66 import plan


class Cases(unittest.TestCase):
    def setUp(self):
        self.long = Unsold("x", 1, 100, 105, 2, 1)
        self.short = Unsold("y", -1, 100, 95, 2, 1)
        self.spec = {"ctVal": "0.1"}
        self.c = (14, 0)
        self.a = NS(key="a")
        self.b = NS(key="b")
        self.rows = [{"key": k, "qty": 2, "risk": 1, "why": "ok"} for k in ("a", "b")]

    def test_manifest(self):
        manifest()

    def test_before(self):
        self.assertEqual(costs(self.c, "adverse", SHIFT - 1), self.c)

    def test_at(self):
        self.assertEqual(costs(self.c, "adverse", SHIFT), (19, 5))

    def test_after(self):
        self.assertEqual(costs(self.c, "relief", SHIFT + 1), (7, 0))

    def test_no_switch(self):
        self.assertEqual(costs(self.c, "steady", SHIFT + 1), self.c)

    def test_bad_case(self):
        self.assertRaises(ValueError, costs, (14, 1), "steady", SHIFT)

    def test_bad_time(self):
        self.assertRaises(ValueError, costs, self.c, "steady", True)

    def test_bad_switch(self):
        self.assertRaises(ValueError, costs, self.c, "hot", SHIFT)

    def test_empty(self):
        self.assertEqual(future_cap(500, 500, 0, []), inf)

    def test_already_active(self):
        self.assertEqual(future_cap(499, 501, 1, [self.long]), inf)

    def test_below(self):
        self.assertEqual(future_cap(494, 500, 1, [self.long]), inf)

    def test_long(self):
        self.assertAlmostEqual(
            future_cap(500, 500, 1, [self.long]), (5 - 0.0019 * 105) / 2
        )

    def test_short(self):
        self.assertAlmostEqual(
            future_cap(499, 500, 1, [self.short]), (4 - 0.0019 * 95) / 2
        )

    def test_deduct_others(self):
        self.assertAlmostEqual(
            future_cap(500, 500, 2, [self.long, self.short]), (5 - 0.0019 * 105) / 2 - 1
        )

    def test_zero(self):
        self.assertEqual(future_cap(500, 500, 4, [self.short]), 0)

    def test_double(self):
        self.assertRaises(ValueError, future_cap, 500, 500, 3, [self.long] * 2)

    def test_bad_risk(self):
        self.assertRaises(ValueError, future_cap, 500, 500, 0.5, [self.long])

    def test_inconsistent_peak(self):
        self.assertRaises(ValueError, future_cap, 501, 500, 1, [])

    def test_missing(self):
        self.assertRaises(ValueError, future_cap, 500, nan, 0, [])

    def test_wrong_side(self):
        self.assertRaises(ValueError, Unsold, "a", True, 100, 110, 2, 1)

    def test_loss(self):
        self.assertRaises(ValueError, Unsold, "a", -1, 100, 110, 2, 1)

    def test_invalid_units(self):
        self.assertRaises(ValueError, Unsold, "a", 1, 100, 110, 0, 1)

    def test_order(self):
        p = plan()
        p.partial = p.target
        self.assertRaises(ValueError, room, p, self.spec, 2, 500)

    def test_lot(self):
        self.assertRaises(ValueError, room, plan(), self.spec, True, 500)

    def test_spec(self):
        self.assertRaises(ValueError, room, plan(), {"ctVal": "inf"}, 2, 500)

    def test_long_space(self):
        a, b = room(plan(), self.spec, 20, 500)
        self.assertAlmostEqual(a, (4.95 - 0.0019 * (105 + 200.1)) / 2)
        self.assertAlmostEqual(b - a, (7.95 - 0.0019 * 108) / 2)

    def test_short_space(self):
        a, b = room(plan(-1), self.spec, 20, 499)
        self.assertAlmostEqual(a, (3.95 - 0.0019 * (95 + 199.9)) / 2)
        self.assertAlmostEqual(b - a, (7.95 - 0.0019 * 92) / 2)

    def test_too_small(self):
        self.assertLess(room(plan(), self.spec, 1, 499)[0], 0)

    def test_manual(self):
        self.assertRaises(
            ValueError,
            decide,
            60,
            [],
            [NS(owner="manual")],
            [],
            {},
            {},
            {},
            Balance(),
            "bridge",
            None,
        )

    def test_unseen(self):
        self.assertRaises(
            ValueError,
            decide,
            60,
            [],
            [],
            [self.long],
            {},
            {},
            {},
            Balance(),
            "bridge",
            None,
        )

    def test_parent(self):
        self.assertRaises(ValueError, simulate, None, None, [], 60, self.c, "capped")

    def test_serial_wrong_type(self):
        self.assertRaises(
            ValueError, simulate, None, None, [], 60, self.c, "first", serial="yes"
        )

    def test_serial_empty(self):
        self.assertEqual(serial_filter([], [], [], 500), [])

    def test_serial_first(self):
        self.assertEqual(serial_filter([self.b, self.a], self.rows, [], 500), [self.b])
        self.assertEqual(self.rows[0]["qty"], 0)
        self.assertEqual(self.rows[1]["qty"], 2)

    def test_serial_pending(self):
        self.assertEqual(serial_filter([self.b], self.rows, [self.a], 500), [])

    def test_serial_active(self):
        self.assertEqual(
            serial_filter([self.b, self.a], self.rows, [self.a], 500.01),
            [self.b, self.a],
        )

    def test_sparse(self):
        block = list(batches([{"uid": "b"}], ["a", "b", "c"]))
        self.assertEqual(list(map(len, block)), [0, 1, 0])

    def test_extra(self):
        self.assertRaises(ValueError, list, batches([{"uid": "b"}], ["a"]))

    def test_minute(self):
        b = Balance()
        book = Clock(None, NS(case=self.c))
        book.events[120][self.c].append(0.25)
        book.step(60, b)
        self.assertEqual(b.cash, 500.0)
        book.step(120, b)
        self.assertEqual(b.cash, 500.25)
        self.assertEqual(b.floor, 500.125)

    def test_batch_balance(self):
        out = defaultdict(list)
        tx = {"k": {"symbol": "test"}}
        r = NS(
            tx=tx,
            prices={"k": NS(cash=[(60, "a", 0.25), (60, "b", -0.25)])},
            v={"net": 0.0},
        )
        self.assertEqual(timeline(out, r, "u")["under"], 0)
        self.assertEqual(out["settlements"][0]["high"], 500)

    def test_partial_breach(self):
        tx = {"k": {"symbol": "test"}}
        r = NS(
            tx=tx,
            prices={"k": NS(cash=[(60, "a", 0.25), (120, "b", -0.25)])},
            v={"net": 0.0},
        )
        self.assertAlmostEqual(timeline(defaultdict(list), r, "u")["depth"], 0.125)

    def bound_at(self, t):
        x = {
            "entry_time": 60,
            "first": 120,
            "trim": 0,
            "entry": 100,
            "symbol": "z",
            "qty": 20,
        }
        return bound(
            t,
            {"k": {"risk": 1}},
            {"k": x},
            NS(plans={"k": plan()}),
            NS(meta={"z": self.spec}),
            1,
            500,
        )

    def test_fill_unavailable(self):
        self.assertIsNone(self.bound_at(60))

    def test_partial_unavailable(self):
        self.assertAlmostEqual(self.bound_at(120), (5 - 0.0019 * 105) / 2)

    def test_partial_known(self):
        self.assertIsNone(self.bound_at(180))


if __name__ == "__main__":
    unittest.main()
