import unittest
from dataclasses import replace

from account import run
from queue_probe import arrivals, paired
from test_allocation import T, request
from test_minute import SPEC


class Arrivals(unittest.TestCase):
    def setUp(self):
        self.plans = [request(s, 102).plan for s in ["ZZZ", "YYY", "XXX", "WWW", "VVV"]]
        self.plans.append(request("AAA", 104).plan)
        self.specs = {p.symbol: SPEC for p in self.plans}

    def test_order_changes_first_five_only_with_opt_in(self):
        def select(mode, input_order=False):
            _, selected, swaps, _ = run(
                self.plans, self.specs, lambda p: None, mode, input_order=input_order
            )
            return [r["symbol"] for r in selected], len(swaps)

        self.assertEqual(select("fifo")[0][0], "AAA")
        self.assertEqual(select("fifo", True), (["ZZZ", "YYY", "XXX", "WWW", "VVV"], 0))
        self.assertEqual(
            select("bounded", True), (["ZZZ", "YYY", "XXX", "WWW", "AAA"], 1)
        )
        with self.assertRaises(ValueError):
            select("batch", True)

    def test_no_cross_time_shuffle(self):
        later = replace(self.plans[0], end=T + 900)
        for seed in range(8):
            x = arrivals([later] + self.plans, seed)
            self.assertEqual(x[-1], later)
            self.assertEqual(x, arrivals(self.plans[::-1] + [later], seed))

    def test_frozen_arrivals_and_paired_totals(self):
        caps = {p.key: 250 for p in self.plans}
        events = {
            p.key: {"exit_end": T + 120, "net_r": 1.0, "stress_r": 0.9}
            for p in self.plans
        }
        a = paired(self.plans, self.specs, events, caps, 12)
        self.assertEqual(a, paired(self.plans[::-1], self.specs, events, caps, 12))
        self.assertEqual(a["fifo_n"], 5)
        self.assertEqual(a["bounded_n"], 5)
        self.assertAlmostEqual(a["delta_net"], 0)
        self.assertAlmostEqual(a["delta_stress"], 0)
