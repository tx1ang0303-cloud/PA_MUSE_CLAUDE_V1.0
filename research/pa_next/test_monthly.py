"""Regression checks around paper-only sizing, guardrails and independent windows."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from account import amounts, choose
from chain_study import FloorBudget
from monthly_run import local
from paper_size import PaperSize, profile
from recent_replay import PERIODS, interval
from window_account import run


class MonthlyChecks(unittest.TestCase):
    def setUp(self):
        self.plan = SimpleNamespace(
            entry=10.0, stop=9.99, side=1, symbol="ABC", key="test"
        )
        self.spec = {"minSz": "1", "ctVal": "0.01", "lotSz": "1"}

    def test_current_is_default(self):
        self.assertIs(profile(None), PaperSize.CURRENT)
        q, r, m = amounts(self.plan, self.spec, 500)
        self.assertEqual(
            (q, r, m), amounts(self.plan, self.spec, 500, sizing=PaperSize.CURRENT)
        )
        self.assertLessEqual(r, 1.25)
        self.assertTrue(89 < m <= 90)
        self.assertEqual(q % 2, 0)
        self.assertGreater(
            amounts(self.plan, self.spec, 500, sizing=PaperSize.AMOUNT)[2], 179
        )

    def test_tighter_cap_binds(self):
        ref = amounts(self.plan, self.spec, 500, notional=35)
        for p in PaperSize:
            row = amounts(self.plan, self.spec, 500, notional=35, sizing=p)
            self.assertEqual(row, ref)
            self.assertTrue(34 < row[2] <= 35)
            self.assertIsNone(
                amounts(self.plan, self.spec, 500, notional=0.2, sizing=p)
            )

    def test_single_risk(self):
        self.plan.stop = 9.0
        for p in PaperSize:
            qty, r, m = amounts(self.plan, self.spec, 500, sizing=p)
            self.assertLessEqual(r, 500 * p.single)
            self.assertLessEqual(m, 500 * p.nominal)
            self.assertEqual(qty % 2, 0)
            self.assertLess(500 * p.single - r, 0.03)

    def test_only_enums(self):
        for invalid in (1, "RISK", None, (50, 18)):
            with self.assertRaises(ValueError):
                profile(SimpleNamespace(paper_size=invalid))
            with self.assertRaises(ValueError):
                amounts(self.plan, self.spec, 500, sizing=invalid)

    def test_queue_and_unbudgeted_paths_rejected(self):
        for p in list(PaperSize)[1:]:
            with self.assertRaises(ValueError):
                choose(0, [], [], 500, {}, "bounded", sizing=p)
            guard = FloorBudget()
            guard.paper_size = p
            with self.assertRaises(ValueError):
                run([], {}, {}, {}, {}, {}, shock=True, budget=guard)
            with self.assertRaises(ValueError):
                run(
                    [],
                    {},
                    {},
                    {},
                    {},
                    {},
                    shock=True,
                    budget=guard,
                    journal=object(),
                    arrivals_test=True,
                )

    def test_locked_floor_shared(self):
        for p in PaperSize:
            guard = FloorBudget()
            guard.paper_size = p
            self.assertEqual(guard.floor(), 493.75)
            guard.settled(1, 503.0)
            self.assertEqual(guard.floor(), 501.5)
            guard.settled(2, 502.0)
            self.assertEqual(guard.floor(), 501.5)

    def test_month_boundaries_and_short_series(self):
        for name, n in zip(
            ("calendar", "rolling", "sep", "oct", "nov", "dec"),
            (91, 91, 30, 31, 30, 12),
            strict=True,
        ):
            start, finish = PERIODS[name]
            self.assertEqual(finish - start, n * 86400)
        self.assertIsNone(interval([1.0] * 7)["lower"])

    def test_no_network_fallback(self):
        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            local("test", 60, 120, 180, {}, Path(d))
