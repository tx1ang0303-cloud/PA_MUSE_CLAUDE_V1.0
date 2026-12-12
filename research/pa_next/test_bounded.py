import unittest
from dataclasses import replace

import numpy as np

from account import run
from allocation import Confirmation
from bounded_queue import BoundedQueue
from prepare import compress
from swap_audit import collapse
from test_allocation import T, book, four, pending, request
from test_minute import SPEC


class Replacement(unittest.TestCase):
    def queue(self):
        v = pending()
        q = BoundedQueue(replace(book(*four(), v), risk_cap=10, margin_cap=10))
        ack = Confirmation("demo", v.key, v.exchange_id, "cancelled", 0, True)
        receipt = replace(book(*four()), seq=11, now=T + 1, risk_cap=10, margin_cap=10)
        return q, ack, receipt

    def test_same_size(self):
        q, ack, s = self.queue()
        x = request()
        self.assertEqual(q.submit(x).action, "await_cancel")
        self.assertEqual(len(q.snapshot.slots), 5)
        self.assertEqual(
            q.confirm(ack, s, replace(x, checked_at=T + 1)).action, "paper_reserve"
        )
        self.assertEqual(len(q.snapshot.slots), 5)

    def test_excess_before_cancel(self):
        for kw in [{"risk": 1.01}, {"margin": 1.01}]:
            q, _, _ = self.queue()
            self.assertEqual(q.submit(replace(request(), **kw)).action, "hold")
            self.assertIsNone(q.waiting)

    def test_excess_after_cancel(self):
        for kw in [{"risk": 0.81}, {"margin": 0.82}, {"margin": None}]:
            q, ack, s = self.queue()
            x = replace(request(), risk=0.8, margin=0.8)
            self.assertEqual(q.submit(x).action, "await_cancel")
            self.assertEqual(
                q.confirm(ack, s, replace(x, checked_at=T + 1, **kw)).action, "abandon"
            )
            self.assertEqual(len(q.snapshot.slots), 4)

    def test_fill_race_dominates_increase(self):
        q, ack, s = self.queue()
        x = request()
        q.submit(x)
        self.assertEqual(
            q.confirm(replace(ack, cumulative=0.1), s, replace(x, risk=2)).action,
            "reconcile",
        )
        self.assertTrue(q.frozen)

    def test_chain(self):
        r = dict(old="A", new="B", weak=1, strong=2, signal=T)
        t = dict(old="B", new="C", weak=2, strong=3, signal=T)
        self.assertEqual(collapse([r, t]), [dict(r, new="C", strong=3, links=2)])
        for row in [dict(t, signal=T + 900), dict(t, strong=1), dict(t, new="A")]:
            with self.assertRaises(ValueError):
                collapse([r, row])

    def test_aggregate_zero(self):
        a = np.array([[T + i * 60, 10, 10, 10, 10, 0] for i in range(15)])
        a[2, 1:] = [8, 9, 7, 9, 2]
        a[8, 1:] = [9, 9, 6, 6, 3]
        self.assertEqual(compress(a).tolist(), [[T, 8, 9, 6, 6, 5]])

    def test_daily_lock(self):
        def at(symbol, t):
            p = request(symbol).plan
            return replace(
                p,
                key=p.key.replace(str(T), str(t)),
                end=t,
                decision_time=t,
                expiry=t + 900,
            )

        plans = [at("AAA", t) for t in (T, T + 900, T + 86400)]

        def result(p):
            return dict(net_r=-5.0, stress_r=-6.0, exit_end=p.end + 180)

        _, d, _, m = run(plans, {"AAA": SPEC}, result, "bounded")
        self.assertEqual(m["daily_freeze"], 1)
        self.assertEqual([r["signal"] for r in d], [T, T + 86400])

    def test_min_size_before_cancel(self):
        items = [
            request(s, goal=101.7 if s == "AAA" else 106).plan
            for s in ["AAA", "BBB", "CCC", "DDD", "EEE", "ZZZ"]
        ]
        specs = {x.symbol: SPEC for x in items}
        specs["AAA"] = dict(SPEC, lotSz=".25")
        specs["ZZZ"] = dict(SPEC, minSz=".33")
        _, _, changes, t = run(items, specs, lambda p: None, "bounded")
        self.assertFalse(changes)
        self.assertEqual(t["no_split_after_cap"], 1)
