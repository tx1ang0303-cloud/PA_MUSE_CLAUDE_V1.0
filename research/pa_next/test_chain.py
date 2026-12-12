import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from allocation import Confirmation, split_rooms
from archive import utc
from bounded_queue import BoundedQueue
from chain_cash import Journal, postings
from chain_check import resample
from chain_inputs import END, PROTOCOL, START
from chain_study import FloorBudget, cohorts, weekly
from edge_budget import shock_rate, swap_limit
from test_allocation import T, book, four
from test_legs import pair


class Cash(unittest.TestCase):
    def setUp(self):
        self.t = START + 60
        t = self.t
        self.a = np.array(
            [[t + i, 100.0, 101.0, 99.0, 100.0, 10.0] for i in range(0, 240, 60)]
        )
        self.f = np.array([[t + i, 0.001] for i in range(0, 300, 60)])
        tape = SimpleNamespace(
            meta={"X": {"ctVal": 1}}, prices=lambda y, s: (self.a, self.f)
        )
        self.j = Journal(tape, {"one": "test", "two": "test"}, 14)
        self.e = dict(
            key="one",
            symbol="X",
            entry_time=t,
            exit_end=t + 240,
            qty=2,
            entry=100.0,
            first=t + 120,
            half=101.0,
            trim=0,
            trim_px=0.0,
            side=1,
            final_px=99.0,
            net=-1.06,
        )

    def test_funding_before_partial(self):
        events = list(postings(self.e, self.a, self.f, 1, 14))
        self.assertEqual(
            [x[2] for x in events if x[1] == "funding"], [-0.2, -0.2, -0.1]
        )
        self.assertAlmostEqual(sum(x[2] for x in events), -1.06)

    def test_short_cut(self):
        e = dict(self.e, side=-1, trim=self.t + 120, trim_px=101.0, first=0)
        events = list(postings(e, self.a, self.f, 1, 14))
        self.assertAlmostEqual(sum(x[2] for x in events), -0.06)
        self.assertAlmostEqual(next(x[2] for x in events if x[1] == "trim"), -1.1414)

    def test_equal_stamp_before_new_signal(self):
        self.j.register(self.e)
        self.j.register(dict(self.e, key="two"))
        self.assertEqual(list(self.j.drain(self.t)), [])
        batch = list(self.j.drain(self.t + 60))
        self.assertEqual(len(batch), 1)
        self.assertAlmostEqual(batch[0][1], -0.56)
        self.assertEqual(list(self.j.drain(self.t + 60)), [])
        self.assertEqual(len(list(self.j.drain(self.t + 240))), 3)
        self.j.verify(497.88)

    def test_reject_double_booking_and_backfill(self):
        self.j.register(self.e)
        with self.assertRaises(ValueError):
            self.j.register(self.e)
        list(self.j.drain(self.t + 120))
        with self.assertRaises(ValueError):
            self.j.register(dict(self.e, key="two"))
        with self.assertRaises(ValueError):
            list(self.j.drain(self.t))

    def test_reject_ambiguous_or_incorrect(self):
        with self.assertRaises(ValueError):
            self.j.register(dict(self.e, trim=self.t))
        with self.assertRaises(ValueError):
            self.j.register(dict(self.e, key="two", net=0))

        self.assertFalse(self.j.seen or self.j.pending)
        self.j.register(self.e)

    def test_bad_funding_data(self):
        for a, f in [(self.a[:2], self.f), (self.a, np.repeat(self.f, 2, axis=0))]:
            with self.assertRaises(ValueError):
                list(postings(self.e, a, f, 1, 14))

    def test_entry_and_exit_same_minute(self):
        self.j.register(
            dict(self.e, first=0, exit_end=self.t + 60, final_px=100, net=-0.56)
        )
        t, value = list(self.j.drain(self.t + 60))[0]
        self.assertEqual(t, self.t + 60)
        self.assertAlmostEqual(value, -0.56)

    def test_inactive_weeks(self):
        w = weekly([{"time": START + 7 * 86400, "change": 2}], END)
        self.assertEqual(len(w), 127)
        self.assertEqual(w[1], 2)
        self.assertEqual(w.sum(), 2)
        self.assertEqual(resample(np.zeros(50))["lower"], 0)

    def test_nonoverlap(self):
        a = [(utc(i), utc(j)) for i, j in PROTOCOL["bridges"].values()]
        self.assertTrue(all(i < j for i, j in a))
        self.assertTrue(all(j <= k for (_, j), (k, _) in zip(a, a[1:])))
        self.assertEqual(sum(j - i for i, j in a), 74 * 86400000)
        self.assertEqual(len(set(cohorts())), 29)

    def test_floor_no_new_risk(self):
        b = FloorBudget()
        v, x = pair()
        b.settled(10, 503)
        b.settled(20, 501.5)
        self.assertEqual(b.floor(), 501.5)
        self.assertEqual(
            b.restrict(T, [x.plan], [], {x.plan.key: 100.0}, 501.5)[x.plan.key], 0
        )
        self.assertEqual(b.multiplier(4), 1)


class Queue(unittest.TestCase):
    def test_better_score_does_not_beat_cost(self):
        v, x = pair()
        x = replace(
            x, plan=replace(x.plan, stop=99.4, partial=101.2), risk=0.925, margin=0.99
        )
        s = book(*four(), v)
        self.assertEqual(BoundedQueue(s, dual=True).preview(x).action, "await_cancel")
        self.assertEqual(
            BoundedQueue(s, dual=True, shock=True).preview(x).action, "hold"
        )

    def test_recheck_after_confirmation(self):
        v, x = pair()
        x = replace(
            x, plan=replace(x.plan, stop=99.4, partial=101.2), risk=0.95, margin=0.99
        )
        q = BoundedQueue(book(*four(), v), dual=True, shock=True)
        self.assertEqual(q.submit(x).action, "await_cancel")
        ack = Confirmation("demo", v.key, v.exchange_id, "cancelled", 0, True)
        after = replace(book(*four()), seq=11, now=T + 60)
        narrowed = replace(x, risk=0.925, checked_at=T + 60, margin=0.96)
        self.assertEqual(q.confirm(ack, after, narrowed).action, "abandon")

    def test_stressed_cap(self):
        v, x = pair()
        p = replace(x.plan, stop=99.2)
        bounds = [
            shock_rate(v.request.plan, g) / shock_rate(p, g) for g in (0.01, 0.02)
        ]
        self.assertLess(bounds[1], bounds[0])
        self.assertAlmostEqual(swap_limit(p, v), min(bounds))

    def test_bad_comparison_fee(self):
        v, x = pair()
        for bp in (True, 14.0, 13, None):
            with self.assertRaises(ValueError):
                split_rooms(x.plan, fee_bps=bp)
