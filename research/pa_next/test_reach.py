"""Boundary, symmetry, identity, clock, displacement and economic reconciliation."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from account import choose
from reach import measure, permissions, shortlist, unchanged
from reach_verify import effect, exact
from test_timing import example


def case(d=1):
    p, _, z = example(d)
    z[:, 1:5] = [100, 103, 99, 102]
    if d < 0:
        z[:, 1:5] = 200 - z[:, [1, 3, 2, 4]]
    return p, z


def read(p, z):
    return measure(p, z, owner="system")


class Reach(unittest.TestCase):
    def test_symmetry(self):
        for d in (-1, 1):
            p, z = case(d)
            e = read(p, z)
            self.assertEqual(
                [e.allow(k) for k in ("near", "body", "press", "target")],
                [True, True, True, False],
            )
            self.assertEqual((e.span, e.move, e.gap, e.remaining), (4, 2, 1, 6))

    def test_body_equality(self):
        p, z = case()
        z[0, 1] = 101
        self.assertTrue(read(p, z).allow("press"))
        z[0, 1] = 101.001
        self.assertFalse(read(p, z).allow("body"))

    def test_wick(self):
        p, z = case()
        z[0, 2] = 105
        self.assertTrue(read(p, z).allow("press"))
        z[0, 2] += 0.001
        self.assertTrue(read(p, z).allow("body"))
        self.assertFalse(read(p, z).allow("press"))

    def test_span_boundary(self):
        p, z = case()
        z[:, 1:5] = [101, 102, 101, 102]
        self.assertTrue(read(p, z).allow("near"))
        z[:, 1:5] = [101.01, 102, 101.01, 102]
        self.assertFalse(read(p, z).allow("near"))

    def test_extended_move(self):
        p, z = case()
        z[0, 1] = z[0, 3] = 96
        self.assertTrue(read(p, z).allow("target"))

    def test_predecision_only(self):
        p, z = case()
        for a in (z[:-1], np.vstack((z, z[-1:])), z[::-1], np.roll(z, 1, 0)):
            with self.assertRaises(ValueError):
                read(p, a)
        z[:, 0] += 60
        with self.assertRaises(ValueError):
            read(p, z)

    def test_zero_volume_cannot_downgrade(self):
        p, z = case()
        z[-1, -1] = 0
        e = read(p, z)
        self.assertTrue(e.allow(None))
        self.assertFalse(e.allow("press"))
        self.assertEqual(permissions([p], {p.key: e}, "near"), {})

    def test_invalid_bar(self):
        p, z = case()
        for i, x in ((2, 100), (4, 104), (3, -1), (2, np.nan), (3, np.inf), (5, -1)):
            y = z.copy()
            y[1, i] = x
            with self.assertRaises(ValueError):
                read(p, y)

    def test_owner(self):
        p, z = case()
        for owner in ("manual", "mixed", "unknown", "external", None):
            with self.assertRaises(ValueError):
                measure(p, z, owner=owner)

    def test_binding(self):
        p, z = case()
        with self.assertRaises(ValueError):
            permissions([replace(p, stop=p.stop - 1)], {p.key: read(p, z)}, "press")
        with self.assertRaises(ValueError):
            permissions([p], {}, "near")
        with self.assertRaises(ValueError):
            read(replace(p, expiry=p.expiry + 60), z)

    def test_independent_scaling(self):
        g = np.random.default_rng(124)
        for d in (-1, 1):
            p, z = case(d)
            for _ in range(100):
                z[:, 1:5] = [100, 104, 96, 100]
                z[-1, 4] = 100 + d * g.uniform(-2, 2.99)
                z[0, 1] = 100 + d * g.uniform(-3, 3)
                e = read(p, z)
                exact(p, z, e.export())
                bad = dict(e.export(), press="" if e.allow("press") else p.entry)
                with self.assertRaises(ValueError):
                    exact(p, z, bad)


class Final(unittest.TestCase):
    def test_preserve_arrivals(self):
        p, _ = case()
        a, b, c = [replace(p, key=x, symbol=x) for x in ("BTC", "ETH", "ADA")]
        held = SimpleNamespace(request=SimpleNamespace(plan=b))
        self.assertEqual(shortlist([a, b, c], [held]), [b, c, a])

    def test_unchanged(self):
        a, b, c = [SimpleNamespace(key=i) for i in "abc"]
        for outcome, after in (
            ("uncertain", [a, b]),
            ("missed", [b]),
            ("confirmed", [b, c]),
        ):
            log = [dict(old="a", new="c", outcome=outcome)]
            unchanged(after, dict(a=1, b=1, c=2), [a, b], dict(a=1, b=1), log)
            with self.assertRaises(ValueError):
                unchanged(after, dict(a=1, b=2, c=2), [a, b], dict(a=1, b=1), log)
            with self.assertRaises(ValueError):
                unchanged(after, {}, [a, b], {}, log * 2)

    def test_no_unguarded_batch(self):
        with self.assertRaises(ValueError):
            choose(0, [], [], 500, {}, "fifo", single_attempt=True)

    def test_cost_components(self):
        fills = [
            dict(seed="1", mode=mode, key=k, net=n)
            for mode, x in [
                ("fifo", dict(a=4, b=-2, c=3)),
                ("swap", dict(b=-1, d=6, e=8)),
            ]
            for k, n in x.items()
        ]
        t = effect(
            [dict(seed="1", delta=8, weight=1, avoided=0, extra=14)],
            fills,
            [dict(seed="1", old="a", new="d", outcome="confirmed")],
        )[0]
        self.assertEqual(
            (
                t["replacement"],
                t["displaced"],
                t["indirect"],
                t["resize"],
                t["missed_profit"],
            ),
            (6, -4, 5, 1, 7),
        )
