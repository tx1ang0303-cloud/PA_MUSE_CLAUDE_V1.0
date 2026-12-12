import unittest
from dataclasses import replace

from allocation import Confirmation, Slot, propose, valid_book
from bounded_queue import BoundedQueue
from test_allocation import T, book, position, request


def work(x):
    p = x.plan
    return Slot(
        p.key,
        p.symbol,
        "system",
        "working",
        x.risk,
        x.margin,
        True,
        0,
        "paper" + p.key,
        x,
    )


class Directions(unittest.TestCase):
    def setUp(self):
        self.short = work(request("ETH", goal=102, side=-1))
        self.long = work(request("ADA", goal=102.5, side=1))
        self.spec = ((T, "crypto", 1, 1), (T, "crypto", -1, 1))
        self.s = replace(book(self.long, self.short), directions=self.spec)
        self.x = request("SOL", goal=104)
        self.ack = Confirmation(
            "demo", self.long.key, self.long.exchange_id, "cancelled", 0, True
        )
        self.fresh = replace(self.x, checked_at=T + 1)
        self.new = replace(self.s, seq=11, now=T + 1, slots=(self.short,))

    def test_oldest_or_lowest_outside_direction_cannot_release_it(self):
        self.assertEqual(propose(self.s, self.x).victim, self.long.key)
        s = replace(self.s, slots=(self.short, position("ADA")))
        self.assertEqual(propose(s, self.x).action, "hold")

    def test_distant_targets_tie_after_cap(self):
        s = replace(self.s, slots=(work(request("ADA", goal=103)), self.short))
        self.assertEqual(propose(s, self.x).action, "hold")

    def test_no_other_side_eviction_with_full_position(self):
        s = replace(
            self.s, slots=(self.short, replace(self.long, state="position", filled=1))
        )
        self.assertEqual(propose(s, self.x).action, "hold")

    def test_recheck_with_unchanged_direction(self):
        q = BoundedQueue(self.s)
        self.assertEqual(q.submit(self.x).action, "await_cancel")
        self.assertEqual(
            q.confirm(self.ack, self.new, self.fresh).action, "paper_reserve"
        )

    def test_missing_changed_and_stale_limits(self):
        for fresh in (
            replace(self.new, directions=None),
            replace(self.new, directions=((T, "crypto", 1, 2),)),
            replace(self.new, now=T + 900),
        ):
            q = BoundedQueue(self.s)
            self.assertEqual(q.submit(self.x).action, "await_cancel")
            self.assertEqual(q.confirm(self.ack, fresh, self.fresh).action, "reconcile")
            self.assertTrue(q.frozen)

    def test_ack_fill_or_partial(self):
        q = BoundedQueue(self.s)
        q.submit(self.x)
        self.assertEqual(
            q.confirm(replace(self.ack, cumulative=0.25), self.new, self.fresh).action,
            "reconcile",
        )
        self.assertTrue(q.frozen)

    def test_new_position_during_cancel(self):
        q = BoundedQueue(self.s)
        q.submit(self.x)
        other = work(request("XRP", goal=103))
        moved = replace(
            self.new, slots=(self.short, replace(other, state="partial", filled=0.1))
        )
        self.assertEqual(q.confirm(self.ack, moved, self.fresh).action, "abandon")

    def test_invalid_or_missing_bucket(self):
        for bad in [
            (),
            self.spec * 2,
            ((T, "crypto", 1, True),),
            ((T, "crypto", 0, 1),),
            ((T, "crypto", 1, 6),),
        ]:
            self.assertFalse(valid_book(replace(self.s, directions=bad)))
        self.assertEqual(
            propose(replace(self.s, directions=(self.spec[1],)), self.x).action, "hold"
        )

    def test_capped_budget_still_applies(self):
        q = BoundedQueue(self.s)
        self.assertEqual(q.submit(replace(self.x, risk=1.01)).action, "hold")
        q.submit(self.x)
        self.assertEqual(
            q.confirm(self.ack, self.new, replace(self.fresh, margin=1.01)).action,
            "abandon",
        )
