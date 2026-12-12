import unittest
from types import SimpleNamespace

import numpy as np

from entry_repair import corrected
from entry_rules import DAY, Pause, assess
from entry_study import attribution
from entry_verify import check_pause
from payoff_study import ranking
from test_legs import chart, plans


class ClosedBars(unittest.TestCase):
    def pair(self, short):
        b = chart()
        if short:
            b[:, 1:5] = 200 - b[:, [1, 3, 2, 4]]
        p = ranking(plans(b)[-1], "floor")
        return b, p

    def test_two_sides(self):
        for short in (False, True):
            b, p = self.pair(short)
            e = assess(p, b, 1000)
            self.assertTrue(e.allow("defend"))
            self.assertFalse(e.allow("hold"))
            b[-2, 1:5] = [103, 104, 102, 103.5] if short else [97, 98, 96, 96.5]
            a = assess(p, b, 1000)
            self.assertEqual(a.two, b[-2, 0])
            self.assertFalse(a.strong)
            self.assertFalse(a.allow("combined"))

    def test_one_through_bar(self):
        for short in (False, True):
            b, p = self.pair(short)
            b[-1, 1:5] = [102.4, 105, 102, 104] if short else [97.6, 98, 95, 96]
            e = assess(p, b, 1000)
            self.assertEqual(e.strong, p.end)
            self.assertFalse(e.two)
            self.assertFalse(e.allow("defend"))

    def test_exact_age_and_invalid_data(self):
        b, p = self.pair(False)
        start = (p.end - 30 * DAY) * 1000
        self.assertTrue(assess(p, b, start).allow("seasoned"))
        self.assertFalse(assess(p, b, start + 1).allow("seasoned"))
        with self.assertRaises(ValueError):
            assess(p, b, 0)
        later = b[-1].copy()
        later[0] += 14400
        later[6] += 1
        with self.assertRaises(ValueError):
            assess(p, np.vstack([b, later]), start)
        for i, x in [(5, 0), (6, 0), (2, np.nan), (3, 999)]:
            broken = b.copy()
            broken[-1, i] = x
            with self.assertRaises(ValueError):
                assess(p, broken, start)


class Streak(unittest.TestCase):
    def test_tied_and_release(self):
        pause = Pause()
        t = [
            dict(exit_end=1, net=-0.1),
            dict(exit_end=1, net=0.05),
            dict(exit_end=2, net=-0.05),
            dict(exit_end=3, net=1.0),
        ]
        for stamp in [1, 2, 3]:
            pause.completed(stamp, [r["net"] for r in t if r["exit_end"] == stamp])
        self.assertEqual(pause.streak, 0)
        p = SimpleNamespace(end=DAY + 1, key="p")
        self.assertTrue(pause.block(p.end, [p]))
        self.assertFalse(pause.block(DAY + 2, [p]))
        self.assertEqual(len(check_pause([p], [], t, pause)), 3)
        with self.assertRaises(ValueError):
            check_pause([p], [dict(key=p.key)], t, pause)

    def test_clock(self):
        p = Pause()
        self.assertEqual(check_pause([], [], [], p), [])
        for t in [5, 6, 8]:
            p.completed(t, [-0.1])
        self.assertEqual(p.until, DAY + 8)
        for stamp, values in [(8, [0]), (7, [0]), (9, []), (9, [np.inf])]:
            with self.assertRaises(ValueError):
                p.completed(stamp, values)
        with self.assertRaises(ValueError):
            p.block(6, [])


class Upgrade(unittest.TestCase):
    def test_only_bad_to_good(self):
        from dataclasses import replace

        from allocation import Confirmation
        from bounded_queue import BoundedQueue
        from test_allocation import T, book, four
        from test_legs import pair

        v, x = pair()
        x = replace(
            x, plan=replace(x.plan, stop=99.4, partial=101.2), risk=0.95, margin=0.99
        )
        s = book(*four(), v)
        for upgrade in (
            {},
            {x.plan: True},
            {v.request.plan: False},
            {x.plan: 1, v.request.plan: 0},
            {x.plan: True, v.request.plan: True},
            {x.plan: False, v.request.plan: False},
            {replace(x.plan, target=x.plan.target + 1): True, v.request.plan: False},
        ):
            self.assertEqual(
                BoundedQueue(s, dual=True, shock=True, upgrade=upgrade)
                .preview(x)
                .action,
                "hold",
            )
        grades = {v.request.plan: False, x.plan: True}
        with self.assertRaises(ValueError):
            BoundedQueue(s, dual=True, upgrade=grades)
        q = BoundedQueue(s, dual=True, shock=True, upgrade=grades)
        grades.clear()
        self.assertEqual(q.submit(x).action, "await_cancel")
        self.assertEqual(len(q.snapshot.slots), 5)
        ack = Confirmation("demo", v.key, v.exchange_id, "cancelled", 0.1, True)
        self.assertEqual(
            q.confirm(ack, s, replace(x, checked_at=T + 60)).action, "reconcile"
        )
        self.assertTrue(q.frozen)


class CrossCheck(unittest.TestCase):
    def test_repair(self):
        minutes = np.array(
            [(i * 60, 99, 101, 98, 100, 1, 2, 199, 1) for i in range(240)], float
        )
        row = np.array([0, 99, 101, 98, 100, 240, 480, 0, 1], float)
        self.assertEqual(corrected(row, minutes, 2), 240 * 199)
        for col in (1, 2, 3, 4, 5, 6):
            bad = row.copy()
            bad[col] += 0.1
            with self.assertRaises(ValueError):
                corrected(bad, minutes, 2)
        for idx in (0, 6, 7, 8):
            bad = minutes.copy()
            bad[1, idx] = 0
            with self.assertRaises(ValueError):
                corrected(row, bad, 2)

    def test_opportunity_cost(self):
        before = [
            dict(key="old", net=-2),
            dict(key="better", net=3),
            dict(key="held", net=1),
        ]
        after = [dict(key="extra", net=-0.5), dict(key="held", net=2)]
        z = attribution(before, after)
        self.assertEqual(
            (z["avoided"], z["missed"], z["extra"], z["weight"], z["delta"]),
            (2, 3, -0.5, 1, -0.5),
        )
