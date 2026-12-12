import unittest
from dataclasses import replace

import numpy as np

from account import run
from allocation import Confirmation
from balance_gate import bounds, mask
from balance_queue import direct
from balance_study import member
from bounded_queue import BoundedQueue
from channel import DAY, WEEK, monday
from stage_rank import Record
from test_allocation import T, book, four, pending, request
from test_minute import SPEC


class Fitting(unittest.TestCase):
    def test_hide(self):
        x = tuple(range(1, 20))
        self.assertEqual(mask(x, True), (0.0, 2, 0.0, *x[3:]))
        self.assertEqual(mask(x, False), x)
        with self.assertRaises(ValueError):
            mask(x[:18], True)

    def test_controls(self):
        r = dict(evaluate="1", period="2026", cohort="G")
        self.assertEqual(
            [member(r, c) for c in ("all", "combined", "G26", "2025", "F26")],
            [True, False, True, False, False],
        )
        self.assertFalse(member(dict(r, evaluate="0"), "all"))
        self.assertTrue(member(dict(r, cohort="E"), "expanded"))
        self.assertFalse(member(dict(r, cohort="F"), "expanded"))

    def test_region(self):
        w = monday(T) + 100 * WEEK
        rows = [
            Record(
                str(i), "stock", w - (1 + i % 8) * WEEK, w - DAY, False, (1.0,) * 19, -1
            )
            for i in range(60)
        ]

        def check(xs):
            return bounds(xs, w, "stock", 1.0)

        self.assertTrue(np.array_equal(check(rows), np.ones((2, 2))))
        self.assertIsNone(check(rows[:-1]))
        self.assertIsNone(check([replace(r, signal=w - WEEK) for r in rows]))
        old = rows[-1]
        for r in (
            replace(old, missing=1),
            replace(old, signal=w - 4 * DAY),
            replace(old, signal=w - 52 * WEEK - 1),
            replace(old, settled=w),
            replace(old, market="crypto"),
            replace(old, features=(-1.0,) * 19),
            replace(old, reserved=True),
        ):
            self.assertIsNone(check(rows[:-1] + [r]))


class Dual(unittest.TestCase):
    def setUp(self):
        self.old = pending()
        self.new = request()
        self.ledger = book(*four(), self.old)
        self.data = {
            self.old.request.plan: (monday(T), 10),
            self.new.plan: (monday(T), 20),
        }
        self.ack = Confirmation(
            "demo", self.old.key, self.old.exchange_id, "cancelled", 0, True
        )
        self.post = replace(book(*four()), seq=11, now=T + 60)
        self.fresh = replace(self.new, checked_at=T + 60)

    def make(self):
        q = BoundedQueue(self.ledger, edges=self.data)
        self.assertEqual(q.submit(self.new).action, "await_cancel")
        self.assertEqual(len(q.snapshot.slots), 5)
        self.assertEqual(q.submit(request("LINK")).action, "blocked")
        return q

    def test_confirm(self):
        q = self.make()
        self.assertEqual(
            q.confirm(self.ack, self.post, self.fresh).action, "paper_reserve"
        )
        self.assertEqual(len(q.snapshot.slots), 5)
        self.assertEqual(q.snapshot.slots[-1].key, self.new.plan.key)

    def test_uncertain(self):
        for ack in [
            replace(self.ack, cumulative=0.01),
            replace(self.ack, verified=False),
            replace(self.ack, exchange_id="other"),
        ]:
            q = self.make()
            self.assertEqual(q.confirm(ack, self.post, self.fresh).action, "reconcile")
            self.assertTrue(q.frozen)
            self.assertEqual(len(q.snapshot.slots), 5)

    def test_old_not_replaceable(self):
        for old in [
            replace(self.old, filled=0.1),
            replace(self.old, owner="manual"),
            replace(self.old, role="protect"),
        ]:
            q = BoundedQueue(book(*four(), old), edges=self.data)
            self.assertNotEqual(q.submit(self.new).action, "await_cancel")
            self.assertIsNone(q.waiting)

    def test_after_resize(self):
        for final in [
            None,
            replace(self.fresh, risk=0.5),
            replace(self.fresh, margin=1.1),
            replace(self.fresh, plan=replace(self.fresh.plan, target=105)),
        ]:
            q = self.make()
            self.assertEqual(q.confirm(self.ack, self.post, final).action, "abandon")
            self.assertEqual(len(q.snapshot.slots), 4)

    def test_cash_tie_or_below(self):
        for risk in [0.5, 0.499]:
            q = BoundedQueue(self.ledger, edges=self.data)
            self.assertEqual(q.submit(replace(self.new, risk=risk)).action, "hold")
        q = BoundedQueue(self.ledger, edges=self.data)
        self.assertEqual(q.submit(replace(self.new, risk=0.501)).action, "await_cancel")

    def test_quality_tie(self):
        x = request(goal=102)
        self.data[x.plan] = (monday(T), 200)
        q = BoundedQueue(self.ledger, edges=self.data)
        self.assertEqual(q.submit(x).action, "hold")

    def test_unusable_values(self):
        for value in [
            None,
            (monday(T), 0),
            (monday(T), True),
            (monday(T), 201),
            (monday(T), float("nan")),
            (monday(T) + WEEK, 21),
            (monday(T) - WEEK, 21),
            (T, 21),
        ]:
            data = self.data.copy()
            data[self.new.plan] = value
            self.assertEqual(
                BoundedQueue(self.ledger, edges=data).submit(self.new).action, "hold"
            )
        self.assertEqual(
            BoundedQueue(self.ledger, edges={}).submit(self.new).action, "hold"
        )

    def test_free_slot(self):
        q = BoundedQueue(book(*four()), edges={})
        self.assertEqual(q.submit(self.new).action, "paper_reserve")
        with self.assertRaises(ValueError):
            run(
                [self.new.plan], {"ETH": SPEC}, lambda p: None, policy="batch", edges={}
            )

    def test_signed_difference(self):
        events = dict(old=dict(stress_r=-0.5), new=dict(stress_r=0.8))
        r = dict(old="old", new="new", old_risk=1.0, risk=0.75)
        self.assertAlmostEqual(
            direct(dict(r, outcome="confirmed"), events, "stress"), 1.1
        )
        self.assertEqual(direct(dict(r, outcome="uncertain"), events, "stress"), 0.0)
        self.assertEqual(direct(dict(r, outcome="missed"), events, "stress"), 0.5)
        self.assertEqual(direct(dict(r, outcome="confirmed"), {}, "stress"), 0.0)
        with self.assertRaises(ValueError):
            direct(dict(r, outcome="stale"), events, "stress")
