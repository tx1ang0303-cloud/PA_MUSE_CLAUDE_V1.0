"""Closed-bar chronology, mirrored attempt selection, risk flags and delayed protection."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from allocation import SplitPlan
from attempt_pool import Union
from attempt_setup import observe
from attempt_study import select
from follow_guard import NetGuard

T = 1710000000
UP = (99.9, 100.3, 99.5, 99.7)
DOWN = (99.95, 100.1, 99.3, 99.45)
OUT = (99.9, 100.4, 99.8, 100.3)
STAY = (100.2, 100.9, 99.8, 100.8)


def example(*bars, short=False):
    d = -1 if short else 1
    setup = "L1" if short else "H1"
    p = SplitPlan(
        f"pa1/crypto/BTC/{T}/{setup}/{d}",
        "BTC",
        "crypto",
        setup,
        d,
        T,
        T + 900,
        100,
        100 - 4 * d,
        100 + 10 * d,
        None,
        T,
        T - 3600,
        T - 1800,
        T,
        100 + 6 * d,
        True,
    )
    a = np.array(
        [
            [T + (j * 15 + i) * 60, *r, 10000]
            for j, r in enumerate(bars)
            for i in range(15)
        ],
        float,
    )
    if short:
        a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
    return p, a


def events(*bars, short=False):
    return list(observe(*example(*bars, short=short), 0.01, owner="system"))


class Attempts(unittest.TestCase):
    def test_distinct_second(self):
        rows = events(UP, DOWN, UP)
        self.assertEqual([r["family"] for r in rows], ["single", "double"])
        self.assertEqual([r["attempts"] for r in rows], [1, 2])
        self.assertEqual(rows[1]["stop"], 100.31)
        self.assertEqual(rows[1]["entry"], 99.29)
        self.assertEqual(rows[1]["target"], 92)
        self.assertEqual(rows[1]["partial"], 96)
        self.assertEqual(rows[1]["end"], T + 1800)
        self.assertEqual(rows[1]["expiry"], T + 2700)
        self.assertEqual([r["wide"] for r in rows], [0, 1])

    def test_mirror(self):
        for short in (False, True):
            q = events(UP, DOWN, short=short)[-1]
            self.assertEqual(q["side"], 1 if short else -1)
            self.assertEqual(q["stop"], 99.69 if short else 100.31)
            self.assertEqual(q["entry"], 100.71 if short else 99.29)

    def test_one_breach_many_closes(self):
        seq = events(OUT, STAY, STAY, DOWN)
        self.assertEqual([r["family"] for r in seq], ["hold"])
        self.assertEqual(seq[0]["attempts"], 1)
        self.assertEqual(seq[0]["side"], 1)

    def test_rejection_after_outside_close(self):
        r = events(OUT, (100.3, 100.7, 99.2, 99.7), DOWN)[0]
        self.assertEqual(r["family"], "single+double")
        self.assertEqual(r["stop"], 100.71)
        self.assertEqual(r["attempts"], 2)

    def test_same_clock_terminal(self):
        for x in [(99.9, 106, 98, 98.5), (100, 100.1, 96, 99)]:
            self.assertEqual(events(x, DOWN), [])

    def test_no_peek(self):
        self.assertEqual(events(UP), events(UP, DOWN)[:1])
        p, a = example(UP, DOWN)
        a[-1] = np.nan
        self.assertEqual(next(observe(p, a, 0.01, owner="system")), events(UP)[0])

    def test_incomplete(self):
        p, a = example(UP)
        with self.assertRaises(ValueError):
            list(observe(p, a[:-1], 0.01, owner="system"))
        a[1, 0] = a[0, 0]
        with self.assertRaises(ValueError):
            list(observe(p, a, 0.01, owner="system"))

    def test_zero_quantity(self):
        p, a = example(UP, DOWN)
        a[0, 5] = 0
        self.assertEqual(list(observe(p, a, 0.01, owner="system")), [])

    def test_stock_close(self):
        p, a = example(UP, DOWN)
        stock = replace(
            p, market="stock", exit_by=T + 2700, key=p.key.replace("crypto", "stock")
        )
        self.assertEqual(len(list(observe(stock, a, 0.01, owner="system"))), 1)

    def test_manual_closed(self):
        for owner in ("unknown", "manual", "mixed", None):
            with self.assertRaises(ValueError):
                list(observe(*example(UP), 0.01, owner=owner))

    def test_one_key_in_two_controls(self):
        p, _ = example(UP)
        table = {p.key: {"family": "single+double", "wide": "0"}}
        db = SimpleNamespace(
            plans={p.key: p},
            series={p.key: "late"},
            table=table,
            events={"plain": {}},
            pending={},
        )
        for name in ["double", "single"]:
            self.assertEqual(select(db, "late", name).seq, [])
            self.assertEqual(select(db, "late", name + "_narrow").seq, [p])

    def test_no_duplicate_universe(self):
        tape = SimpleNamespace(meta={"X": {}})
        with self.assertRaises(ValueError):
            Union(tape, tape)


class Protection(unittest.TestCase):
    def test_integrated_exit(self):
        from minute import walk
        from test_timing import T, example

        for d in (1, -1):
            p = example(d)[0]
            a = np.array(
                [[T + i * 60, 101, 101.3, 100.5, 101, 5000] for i in range(38)], float
            )
            a[0, 1:5] = [102, 103.1, 101, 102]
            a[1:16, 1:5] = [100.4, 100.8, 100, 100.3]
            a[15, 1:5] = [100.3, 100.9, 100.2, 100.7]
            a[16, 1:5] = [100.7, 101, 100.5, 100.9]
            a[17:31, 1:5] = [106.5, 107.2, 106.4, 107]
            a[31:, 1:5] = [100, 101, 95, 99]
            if d < 0:
                a[:, 1:5] = 200 - a[:, [1, 3, 2, 4]]
            kwargs = {
                "owner": "system",
                "order": "capped",
                "hours": 72,
                "funding_guard": True,
                "premise": 100,
                "stage_rule": "reserve",
                "overlay": "staged",
                "not_before": T,
                "wait_minutes": 15,
                "take_bounce": True,
                "net_guard": "bar",
            }
            event = walk(p, p.partial, 0.01, a, {}, "swing", **kwargs)
            self.assertEqual(event["wait_reason"], "bounce")
            self.assertEqual(event["trim"], T + 960)
            self.assertFalse(event["first"])
            self.assertEqual(event["net_armed"], T + 1800)
            self.assertGreater(d * (event["stop"] - p.stop), 0)
            for key, val in [
                ("owner", "manual"),
                ("net_guard", "trail"),
                ("take_bounce", False),
            ]:
                with self.assertRaises(ValueError):
                    walk(p, p.partial, 0.01, a, {}, "swing", **{**kwargs, key: val})

    def test_cadence(self):
        for d in (1, -1):
            g = NetGuard("bar", d, 100, 0.01)
            old = 100 - d * 5

            def update(t, m, old, g=g, d=d):
                return g.observe(t, 100 + d * m, 100, 0, 100, 0, 0, 1, old)

            self.assertEqual(update(60, 5, old), old)
            self.assertFalse(g.armed)
            new = update(900, 2, old)
            self.assertEqual(g.armed, 900)
            self.assertGreater(d * (new - 100), 0)
            self.assertEqual(update(960, 6, new), new)
            self.assertEqual(update(1800, 1, new), new)
            self.assertGreater(d * (update(2700, 4, new) - new), 0)

    def test_preserve_prior_guard(self):
        g = NetGuard("bar", 1, 100, 0.01)
        self.assertEqual(g.observe(900, 102, 100, 0, 100, 0, 0, 1, 101.95), 101.95)
        self.assertFalse(g.changed)

    def test_later_cost(self):
        g = NetGuard("bar", 1, 100, 0.01)
        before = g.observe(900, 102, 100, 0, 100, 0, 0, 1, 95)
        after = g.observe(960, 102, 100, 0, 100, 0.02, 0, 1, before)
        self.assertGreater(after, before)

    def test_old_mode(self):
        g = NetGuard("trail", -1, 100, 0.01)
        self.assertLess(g.observe(60, 97, 100, 0, 100, 0, 0, 1, 105), 100)
        self.assertEqual(g.armed, 60)
