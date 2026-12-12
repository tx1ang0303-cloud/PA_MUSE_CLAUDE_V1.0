import unittest
from dataclasses import asdict, replace

import numpy as np

from allocation import Confirmation, SplitPlan, quality, version
from archive import utc
from bounded_queue import BoundedQueue
from legs_inputs import paths
from legs_study import select
from second_entry import scan
from test_allocation import T, book, four, pending, request

SPEC = {"listTime": "0", "tickSz": "0.01"}


def chart():
    t = utc("2026-03-01") // 1000
    z = [(80 + i, 81 + i, 79 + i, 80.8 + i) for i in range(20)]
    z.extend([(98, 98.1, 96.0, 97), (97, 99, 96.5, 98), (97.6, 97.8, 95, 97.4)])
    return np.array(
        [
            (t + 14400 * i, o, h, l, c, 1, t // 14400 + i - 1, 0)
            for i, (o, h, l, c) in enumerate(z)
        ]
    )


def plans(b):
    return list(scan(b, "BTC", "crypto", SPEC, 2026))


class Patterns(unittest.TestCase):
    def test_two_attempts(self):
        first, second = plans(chart())
        self.assertEqual(
            (first["setup"], second["setup"], second["abc"]), ("H1", "H2", 1)
        )
        self.assertEqual(
            (second["entry"], second["stop"], second["partial"], second["target"]),
            (97.81, 94.99, 100, 105),
        )
        self.assertLess(second["leg_a"], second["attempt"])
        self.assertLessEqual(second["attempt"], second["leg_b"])
        self.assertLess(second["leg_b"], second["end"])

    def test_short(self):
        z = chart()
        z[:, 1:5] = 200 - z[:, [1, 3, 2, 4]]
        row = plans(z)[-1]
        self.assertEqual(
            (row["setup"], row["entry"], row["stop"], row["target"], row["abc"]),
            ("L2", 102.19, 105.01, 95, 1),
        )

    def test_no_future(self):
        b = chart()
        self.assertEqual(plans(b[:-1]), plans(b)[:1])
        self.assertEqual(plans(b[:-3]), [])

    def test_ambiguous(self):
        z = chart()
        z[-2, 3] = 95.9
        self.assertEqual(len(plans(z)), 1)

    def test_reset(self):
        z = chart()
        z[-2, 2] = 100
        self.assertEqual(len(plans(z)), 1)

    def test_missing(self):
        self.assertEqual(plans(np.delete(chart(), 11, axis=0)), [])

    def test_rejected_clock(self):
        z = chart()
        z[-1, 0] += 900
        with self.assertRaises(ValueError):
            plans(z)

    def test_wrong_trend(self):
        z = chart()
        z[13, 3] = 78
        self.assertFalse(plans(z))

    def test_pressure(self):
        z = chart()
        z[-1, 4] = 95.4
        self.assertEqual(plans(z)[-1]["abc"], 0)

    def test_no_trigger(self):
        p = dict(plans(chart())[-1], cohort="H", reserved=1)
        a = np.array([[p["end"] + i * 60, 96, 97.8, 95, 97, 10] for i in range(16)])
        self.assertEqual(
            list(paths(p, {"BTC": SPEC}, a, np.empty((0, 2)))),
            [("reserve", None), ("green", None)],
        )

    def test_groups(self):
        rows = [dict(period="2026", cohort=c) for c in ["H", "prior", "G"]]
        self.assertEqual(select(rows, "all"), rows[1:])
        self.assertEqual(select(rows, "H26"), rows[:1])
        self.assertEqual(select(rows, "expanded"), rows)


def pair():
    v = pending()
    a = SplitPlan(**asdict(v.request.plan), partial=101.45, gate=True)
    v = replace(v, request=replace(v.request, plan=a), version=version(a))
    x = request()
    b = SplitPlan(**asdict(x.plan), partial=102.5, gate=True)
    return v, replace(x, plan=b)


class Replacement(unittest.TestCase):
    def setUp(self):
        self.v, self.x = pair()
        self.q = BoundedQueue(book(*four(), self.v), dual=True)
        self.ack = Confirmation(
            "demo", self.v.key, self.v.exchange_id, "cancelled", 0, True
        )
        self.snap = replace(book(*four()), seq=11, now=T + 60)

    def test_cancel(self):
        self.assertEqual(self.q.submit(self.x).action, "await_cancel")
        self.assertEqual(len(self.q.snapshot.slots), 5)
        self.assertEqual(
            self.q.confirm(
                self.ack, self.snap, replace(self.x, checked_at=T + 60)
            ).action,
            "paper_reserve",
        )

    def test_resize(self):
        self.assertEqual(
            self.q.submit(replace(self.x, risk=0.1, margin=0.1)).action, "hold"
        )

    def test_only_last_improves(self):
        y = replace(self.x, plan=replace(self.x.plan, partial=101.4))
        self.assertGreater(quality(y.plan), quality(self.v.request.plan))
        self.assertEqual(self.q.submit(y).action, "hold")

    def test_stale_value_after_cancel(self):
        self.assertEqual(self.q.submit(self.x).action, "await_cancel")
        fresh = replace(self.x, risk=0.1, margin=0.1, checked_at=T + 60)
        self.assertEqual(self.q.confirm(self.ack, self.snap, fresh).action, "abandon")

    def test_partial_ack(self):
        self.q.submit(self.x)
        self.assertEqual(
            self.q.confirm(
                replace(self.ack, cumulative=0.01), self.snap, self.x
            ).action,
            "reconcile",
        )
        self.assertTrue(self.q.frozen)

    def test_nonreplaceable(self):
        for change in [
            dict(owner="manual"),
            dict(state="partial", filled=0.1),
            dict(verified=False),
            dict(role="stop"),
        ]:
            q = BoundedQueue(book(*four(), replace(self.v, **change)), dual=True)
            self.assertIn(q.submit(self.x).action, ["hold", "blocked"])

    def test_budget(self):
        self.assertEqual(self.q.submit(replace(self.x, margin=1.01)).action, "hold")

    def test_type(self):
        with self.assertRaises(ValueError):
            BoundedQueue(book(), dual=1)
