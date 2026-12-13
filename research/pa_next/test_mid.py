"""Boundary and priority fixtures for the optional system-only study."""

import unittest
from dataclasses import replace
from decimal import Decimal
from random import Random
from types import SimpleNamespace

from mid_guard import MODES, BeforeSale, price
from mid_review import loss_stages
from mid_study import restricted
from test_protect import run
from test_timing import T, example


def close(g, offset, value, stop, funding=0.0, reserve=0.0, extreme=None):
    t = T + offset * 60
    g.bar(t, value if extreme is None else extreme, 1)
    return g.close(
        t + 60, value, g.trigger, 0.0, g.trigger, funding, reserve, 1.0, False, stop
    )


class Midpoint(unittest.TestCase):
    def test_aggregation_preserves_numeric_and_csv_flags(self):
        rows = [
            {"green_loss": 1, "green_stage": "before"},
            {"green_loss": "1", "green_stage": "after"},
            {"green_loss": "0", "green_stage": "before"},
        ]
        self.assertEqual(loss_stages(rows), (1, 1))
        rows[1]["green_stage"] = "never"
        with self.assertRaises(ValueError):
            loss_stages(rows)

    def test_manual_isolated(self):
        for mode in MODES:
            with self.assertRaises(ValueError):
                run(1, mode, [], "manual")
        with self.assertRaises(ValueError):
            run(1, "mid_unknown", [])

    def test_symmetric_quarter_then_half(self):
        for d in (1, -1):
            p = example(d)[0]
            g = BeforeSale("mid_stair", p, 0.01)
            stop = p.stop
            first = close(g, 0, p.entry + d * 1.24, stop)
            self.assertEqual(first, stop)
            quarter = close(g, 1, p.entry + d * 1.25, stop)
            self.assertGreater(d * (quarter - stop), 0)
            self.assertLess(d * (quarter - p.entry), 0)
            self.assertEqual(g.quarter, T + 120)
            half = close(g, 2, p.entry + d * 2.5, quarter)
            self.assertGreater(d * (half - p.entry), 0)
            self.assertEqual(g.lock, T + 180)
            self.assertEqual(close(g, 3, p.entry + d * 1.0, half), half)

    def test_exact_decimal_threshold(self):
        p = replace(example()[0], entry=10.1, partial=11.7, stop=9.0)
        g = BeforeSale("mid_halfway", p, 0.01)
        self.assertGreater(close(g, 0, 10.9, p.stop), 10.1)

    def test_price_is_least_affordable_tick(self):
        rng = Random(450)
        for _ in range(600):
            d = rng.choice((-1, 1))
            e, h, x, fee, buffer = (
                round(rng.uniform(10, 2000), 4),
                rng.choice([0.01, 0.001, 0.0025]),
                rng.random() * 0.1,
                rng.choice([0.0014, 0.0019]),
                rng.random() * 0.02,
            )
            v = price(e, d, h, e, x, buffer, fee == 0.0014)

            def pnl(z, d=d, e=e, fee=fee, x=x, buffer=buffer):
                return (
                    d * (z - e)
                    - fee * (e + z)
                    - x
                    - buffer
                    - (0.0005 * e if fee == 0.0019 else 0.0)
                )

            self.assertGreaterEqual(pnl(v), -1e-9)
            self.assertLess(pnl(v - d * h), 1e-9)
            self.assertEqual(Decimal(str(v)) % Decimal(str(h)), 0)

    def test_funding_and_reserve_do_not_relax(self):
        for d in (1, -1):
            p = example(d)[0]
            g = BeforeSale("mid_halfway", p, 0.01)
            a = close(g, 0, p.entry + 3 * d, p.stop, -1.0)
            self.assertEqual(a, price(p.entry, d, 0.01, p.entry, 0.0, 0.0))
            b = close(g, 1, p.entry + 3 * d, a, 0.15, 0.04)
            self.assertGreater(d * (b - a), 0.18)
            self.assertEqual(b, close(g, 2, p.entry + 3 * d, b, -0.1, 0.0))

    def test_gap_and_stop_are_first(self):
        for d in (-1, 1):
            for trial in MODES:
                x = run(d, trial, [(103, 115, 96, 106)])
                self.assertEqual((x["first"], x["reason"], x["lock"]), (0, "stop", 0))
                if trial == "mid_reclaim":
                    x = run(d, trial, [(103, 107, 102, 106), (97, 102, 96, 101)])
                    self.assertEqual(
                        (x["lock"], x["reason"], x["final_px"]),
                        (0, "gap_stop", 100 - 3 * d),
                    )
                    continue
                x = run(d, trial, [(103, 107, 102, 106), (101, 102, 100, 101)])
                self.assertEqual((x["reason"], x["final_px"]), ("gap_stop", 100 + d))
                self.assertEqual(x["exit_end"], T + 120)
                self.assertLess(x["net_r"], 0)

    def test_failure_market_not_backdated(self):
        for d in (-1, 1):
            row = [
                (103, 104.4, 102.9, 104),
                (104, 104.1, 102, 102.3),
                (101, 104, 99, 103),
            ]
            x = run(d, "mid_failure", row)
            self.assertEqual(x["market_exit"], T + 120)
            self.assertEqual(x["exit_end"], T + 180)
            self.assertEqual(x["reason"], "crossed_guard")
            self.assertEqual(x["final_px"], 100 + d)

    def test_no_quiet_failure(self):
        p = example()[0]
        for gap in [True, False]:
            g = BeforeSale("mid_failure", p, 0.01)
            close(g, 0, 104, p.stop, extreme=103)
            if not gap:
                g.bar(T + 60, 102.7, 0)
            self.assertEqual(close(g, 2, 102.5, p.stop), p.stop)
            self.assertEqual(g.failure, 0)

    def test_cannot_tighten_twice_after_sale(self):
        for d in (-1, 1):
            for trial in MODES:
                rows = [(103, 109, 102, 108.5), (108.5, 108.5, 100, 101)]
                a, b = run(d, trial, rows), run(d, "runner", rows)
                self.assertEqual(a["first"], T)
                self.assertEqual(a["moved"], 0)
                for k in ("net_r", "first", "trim", "final_px", "stop", "exit_end"):
                    self.assertEqual(a[k], b[k])

    def test_next_bar_cannot_affect_signal(self):
        for d in (-1, 1):
            for trial in MODES:
                prefix = [(103, 107, 102, 106)]
                if trial == "mid_reclaim":
                    prefix += [(103, 104, 102, 103)] * 14 + [(103, 106, 102, 105)]
                a, b = [
                    run(d, trial, [*prefix, nextbar])
                    for nextbar in ((101, 102, 99, 100), (106, 115, 105, 114))
                ]
                self.assertTrue(a["decisions"])
                self.assertEqual(a["decisions"][0], b["decisions"][0])

    def test_reclaim_waits_for_bar_then_stress_room(self):
        for d in (-1, 1):
            p = example(d)[0]
            g = BeforeSale("mid_reclaim", p, 0.01)
            for i in range(15):
                px = p.entry + d * (1 if i in (0, 8) else 0)
                self.assertEqual(close(g, i, px, p.stop), p.stop)
            self.assertEqual((g.green_at, g.retrace, g.lock), (T + 60, T + 900, 0))
            self.assertEqual(close(g, 15, p.entry + 0.30 * d, p.stop), p.stop)
            self.assertGreater(d * (close(g, 16, p.entry + d, p.stop) - p.entry), 0)
            self.assertEqual(g.lock, T + 1020)

    def test_red_first_does_not_count_as_retrace(self):
        p = example()[0]
        g = BeforeSale("mid_reclaim", p, 0.01)
        close(g, 14, p.entry, p.stop)
        close(g, 15, p.entry + 3, p.stop)
        close(g, 16, p.entry + 3, p.stop)
        self.assertEqual((g.retrace, g.lock), (0, 0))

    def test_size_ceilings_intersect(self):
        p = example()[0]
        db = SimpleNamespace(caps={p.key: 10.0})
        cap = {p.key: (p.end, 5.0, 1)}
        for refs in [(cap, {}), ({}, cap), ({},)]:
            self.assertEqual(restricted(db, [p], refs).caps[p.key], 0.0)
        self.assertAlmostEqual(restricted(db, [p], [cap]).caps[p.key], 5.0)
        self.assertEqual(db.caps[p.key], 10.0)
        with self.assertRaises(ValueError):
            restricted(db, [p], [{p.key: (p.end + 60, 5.0, 1)}])
