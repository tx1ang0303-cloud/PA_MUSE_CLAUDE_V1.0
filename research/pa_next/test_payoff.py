import unittest
from dataclasses import asdict, replace
from decimal import Decimal

import numpy as np

from account import run
from allocation import (
    Confirmation,
    PaperQueue,
    SplitPlan,
    propose,
    quality,
    split_rooms,
    version,
)
from bounded_queue import BoundedQueue
from minute import unit
from paper_delay import PaperDelay
from test_allocation import T, book, four, pending, request
from test_minute import SPEC


def plan(symbol="ETH", half=2, goal=104, d=1, gate=False):
    return SplitPlan(
        **asdict(request(symbol, goal, side=d).plan), partial=100 + d * half, gate=gate
    )


def working(p):
    return replace(
        pending(p.symbol),
        request=replace(request(p.symbol), plan=p),
        version=version(p),
    )


class Halves(unittest.TestCase):
    def test_exact_costs(self):
        for d in [1, -1]:
            p = plan(d=d)
            r = split_rooms(p)
            for i, px in enumerate([p.partial, p.target]):
                x = 100 + d * 0.05
                self.assertAlmostEqual(
                    float(r[i]), (d * (px - x) - 0.0014 * (px + x)) / unit(p)
                )
            self.assertEqual(quality(p), int(sum(min(2, a) for a in r) * 50))

    def test_ties_and_first_leg(self):
        self.assertEqual(quality(plan(goal=110)), quality(plan()))
        self.assertGreater(quality(plan()), quality(plan(half=1, goal=110)))
        self.assertGreater(quality(plan(half=0.8)), 0)
        self.assertFalse(quality(plan(half=0.8, gate=True)))
        self.assertGreater(quality(plan(half=1.2, gate=True)), 0)
        self.assertLess(split_rooms(plan(half=0.8))[0], Decimal("0.5"))

    def test_invalid(self):
        for x in [True, 0, 100, 100.1, 104, 105, float("nan"), float("inf"), None]:
            self.assertEqual(quality(replace(plan(), partial=x)), 0)
        for x in [1, "y", None]:
            self.assertFalse(quality(replace(plan(), gate=x)))

    def test_version_and_tie(self):
        old = working(plan("Z", half=1))
        x = replace(request(), plan=plan())
        s = book(*four(), old)
        self.assertEqual(propose(s, x).victim, old.key)
        for alt in [plan(gate=True), request().plan, plan(half=1)]:
            self.assertEqual(propose(s, replace(x, plan=alt)).action, "hold")
        self.assertEqual(
            propose(book(*four(), replace(old, version="room-v1")), x).action, "hold"
        )

    def test_all_owners_and_fills(self):
        x = replace(request(), plan=plan())
        old = working(plan("ADA", half=1))
        for kw in [
            dict(owner="manual"),
            dict(owner="external"),
            dict(state="partial", filled=0.1),
            dict(state="position", filled=1),
            dict(role="protection"),
            dict(state="reserved"),
            dict(verified=False),
        ]:
            self.assertIn(
                propose(book(*four(), replace(old, **kw)), x).action,
                ("hold", "blocked"),
            )

    def test_do_not_raise_risk_even_in_legacy_queue(self):
        old = working(plan("ADA", half=1))
        x = replace(request(), plan=plan())
        s = replace(book(*four(), old), risk_cap=10, margin_cap=10)
        for kind in [PaperQueue, BoundedQueue]:
            for field in ("risk", "margin"):
                q = kind(s)
                self.assertEqual(q.submit(replace(x, **{field: 1.2})).action, "hold")
                self.assertEqual(q.submit(x).action, "await_cancel")
                ack = Confirmation(
                    s.account, old.key, old.exchange_id, "cancelled", 0, True
                )
                self.assertEqual(
                    q.confirm(
                        ack,
                        replace(s, seq=s.seq + 1, slots=four()),
                        replace(x, **{field: 1.1}),
                    ).action,
                    "abandon",
                )

    def test_cannot_mix(self):
        with self.assertRaises(ValueError):
            run([plan(), request("ABC").plan], {}, lambda p: None)

    def test_skip_unaffordable_weakest(self):
        items = [
            plan("AAA", half=0.6),
            plan("BBB", half=1),
            plan("CCC"),
            plan("DDD"),
            plan("EEE"),
            plan("FFF"),
        ]
        specs = {p.symbol: SPEC for p in items}
        specs["FFF"] = dict(SPEC, minSz=".2")
        caps = {p.key: 100 for p in items}
        caps[items[0].key] = 10
        _, orders, changes, _ = run(
            items, specs, lambda p: None, "bounded", caps=caps, input_order=True
        )
        self.assertEqual(len(orders), 5)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["old"], items[1].key)
        self.assertEqual(changes[0]["new"], items[-1].key)
        self.assertLessEqual(changes[0]["new_risk"], changes[0]["old_risk"])
        self.assertLessEqual(changes[0]["new_margin"], changes[0]["old_margin"])

    def test_budget_feasible_second(self):
        a = working(plan("AAA", half=0.5))
        b = working(plan("BBB", half=1))
        a = replace(a, margin=0.3, request=replace(a.request, margin=0.3))
        s = book(*four()[:3], a, b)
        q = BoundedQueue(s)
        self.assertEqual(q.submit(replace(request(), plan=plan())).victim, b.key)


class DelayTests(unittest.TestCase):
    def setUp(self):
        self.seq = [
            plan(s, half=0.8 if s == "AAA" else 2)
            for s in ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
        ]
        self.bars = {
            p.symbol: np.array(
                [[T + i * 60, 99, 99.5, 98, 99, 2000] for i in range(-15, 15)]
            )
            for p in self.seq
        }

    def simulate(self):
        return run(
            self.seq,
            {p.symbol: SPEC for p in self.seq},
            lambda p: None,
            "bounded",
            caps={p.key: 100 for p in self.seq},
            input_order=True,
            delay=PaperDelay(self.seq, self.bars.get),
        )

    def test_acknowledged(self):
        _, d, c, n = self.simulate()
        self.assertEqual((len(d), len(c), n["confirmed"]), (5, 1, 1))

    def test_candidate_touched(self):
        self.bars["FFF"][15, 2] = 100
        _, d, c, n = self.simulate()
        self.assertEqual((len(d), len(c), n["missed"]), (4, 0, 1))

    def test_old_touched(self):
        self.bars["AAA"][15, 2] = 100
        _, d, c, n = self.simulate()
        self.assertEqual((len(d), len(c), n["uncertain"]), (5, 0, 1))
        self.assertIn(self.seq[0].key, {r["key"] for r in d})

    def test_unavailable_market(self):
        self.bars["FFF"][15, 5] = 0
        _, d, c, n = self.simulate()
        self.assertEqual((len(d), len(c), n["missed"]), (4, 0, 1))

    def test_no_lookahead(self):
        self.bars["AAA"][16, 2] = 100
        self.bars["FFF"][16, 2] = 102
        _, d, c, n = self.simulate()
        self.assertEqual((len(d), len(c), n["confirmed"]), (5, 1, 1))

    def test_short_and_clock(self):
        p = plan("BBB", d=-1)
        a = self.bars[p.symbol]
        a[15:, 1:5] = [102, 103, 101, 102]
        a[16, 3] = 99
        clock = PaperDelay([p], self.bars.get)
        self.assertFalse(clock.crossed(p, T + 60))
        self.assertTrue(clock.crossed(p, T + 120))
        for t in [T + 1, T - 60, T + 900]:
            with self.assertRaises(ValueError):
                clock.crossed(p, t)
        a[4, 0] -= 60
        with self.assertRaises(ValueError):
            PaperDelay([p], self.bars.get).crossed(p, T + 60)
