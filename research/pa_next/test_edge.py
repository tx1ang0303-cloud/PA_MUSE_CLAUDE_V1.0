import unittest
from dataclasses import replace

import numpy as np

from account import run
from allocation import Confirmation
from bounded_queue import BoundedQueue
from edge_study import flows
from minute import walk
from payoff_study import ranking
from stage_verify import path
from test_allocation import T, book, four
from test_legs import chart, pair, plans


def simulate(*, direction=1, overlay="cut", special=None, owner="system", funding=()):
    b = chart()
    if direction == -1:
        b[:, 1:5] = 200 - b[:, [1, 3, 2, 4]]
    p = ranking(plans(b)[-1], "floor")
    prices = (
        [(97.8, 97.9, 97.7, 97.8)]
        + [(96.1, 96.2, 96, 96.1)] * 16
        + [(96, 96.1, 94, 94.1)]
    )
    rows = [(p.end + 60 * i, *z, 20) for i, z in enumerate(prices)]
    for i, v in (special or {}).items():
        rows[i] = (p.end + 60 * i, *v)
    a = np.array(rows, dtype=float)
    if direction == -1:
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    f = np.array([(p.end + 60 * i, rate) for i, rate in funding]).reshape(-1, 2)
    log = []
    e = walk(
        p,
        p.partial,
        0.01,
        a,
        dict(f),
        "swing",
        owner=owner,
        order="capped",
        hours=72,
        funding_guard=True,
        premise=100,
        stage_rule="reserve",
        overlay=overlay,
        trace=log,
    )
    path(dict(flows(e), qty=1, net=e["unit"] * e["net_r"]), a, f, 1.0)
    return e, log


class Reduction(unittest.TestCase):
    def test_long_short(self):
        for d in (1, -1):
            e, log = simulate(direction=d)
            self.assertEqual(e["trim"], e["entry_time"] + 900)
            self.assertEqual(e["cut_signal"], e["trim"])
            self.assertEqual(e["first"], 0)
            self.assertTrue(all(d * (x[3] - x[2]) >= 0 for x in log))
            self.assertGreater(
                e["stress_r"], simulate(overlay="none", direction=d)[0]["stress_r"]
            )

    def test_stop_gap(self):
        e, _ = simulate(special={15: (94, 96, 93, 94, 20)})
        self.assertEqual((e["trim"], e["reason"], e["final_px"]), (0, "gap_stop", 94))

    def test_delay(self):
        e, _ = simulate(special={15: (96, 96, 96, 96, 0)})
        self.assertEqual(e["trim"], e["cut_signal"] + 60)

    def test_recovery(self):
        e, _ = simulate(special={15: (98.8, 99, 98.5, 98.8, 20)})
        self.assertGreater(e["cut_signal"], 0)
        self.assertEqual(e["trim"], 0)

    def test_one_sale(self):
        for d in (1, -1):
            e, _ = simulate(
                direction=d,
                special={
                    15: (96.1, 101, 96.0, 100.5, 20),
                    16: (101, 106, 100.9, 105, 20),
                },
            )
            self.assertEqual(e["trim"], e["milestone"])
            self.assertGreater(e["milestone"], 0)
            self.assertEqual(e["first"], 0)
            self.assertEqual(e["reason"], "target")
            self.assertAlmostEqual(
                e["gross_r"] * e["unit"],
                d * ((e["trim_px"] + e["final_px"]) / 2 - e["entry"]),
            )

    def test_trigger_before_full_window(self):
        e, _ = simulate(
            special={0: (97.2, 97.4, 97, 97.2, 20), 1: (97.8, 97.9, 97.7, 97.8, 20)}
        )
        self.assertEqual((e["trim"], e["cut_signal"]), (0, 0))

    def test_funding(self):
        e, _ = simulate(funding=[(15, 0.0002), (16, 0.0001)])
        self.assertAlmostEqual(e["carry_r"] * e["unit"], 96.1 * (0.0002 + 0.00005))

    def test_manual(self):
        with self.assertRaises(ValueError):
            simulate(owner="manual")

    def test_flat_no_reduction(self):
        e, _ = simulate(overlay="flat")
        self.assertEqual(e["trim"], 0)
        e, _ = simulate(overlay="both", special={1: (98.2, 98.7, 98.1, 98.65, 20)})
        self.assertEqual(e["protected"], e["entry_time"] + 120)
        self.assertEqual(e["trim"], 0)


class Pending(unittest.TestCase):
    def test_adverse_budget(self):
        v, x = pair()
        z = replace(x, plan=replace(x.plan, stop=98.8))
        s = book(*four(), v)
        self.assertEqual(BoundedQueue(s, dual=True).preview(z).action, "await_cancel")
        q = BoundedQueue(s, dual=True, shock=True)
        self.assertEqual(q.submit(z).action, "hold")
        smaller = replace(z, margin=0.9, risk=0.9)
        self.assertEqual(q.submit(smaller).action, "await_cancel")
        self.assertEqual(len(q.snapshot.slots), 5)
        ack = Confirmation("demo", v.key, v.exchange_id, "cancelled", 0, True)
        snap = replace(book(*four()), seq=11, now=T + 60)
        self.assertEqual(
            q.confirm(ack, snap, replace(smaller, checked_at=T + 60)).action,
            "paper_reserve",
        )
        self.assertEqual(len(q.snapshot.slots), 5)

    def test_partial_fill_blocks(self):
        v, x = pair()
        q = BoundedQueue(book(*four(), v), dual=True, shock=True)
        self.assertEqual(q.submit(x).action, "await_cancel")
        ack = Confirmation("demo", v.key, v.exchange_id, "cancelled", 0.5, True)
        self.assertEqual(q.confirm(ack, q.snapshot, x).action, "reconcile")
        self.assertTrue(q.frozen)

    def test_reject_unsupported(self):
        with self.assertRaises(ValueError):
            BoundedQueue(book(), shock=True)
        with self.assertRaises(ValueError):
            run([], {}, lambda p: None, shock=True)
