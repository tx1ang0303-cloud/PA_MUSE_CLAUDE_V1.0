import unittest
from dataclasses import replace

import numpy as np

from depth_extract import Depth, trigger, verify_prints
from depth_guard import Budget, inspect
from depth_pricing import sweep, validate
from depth_public import archive_name
from liquid_study import limit
from liquid_verify import first_passive
from minute import walk
from test_allocation import T, request
from test_minute import SPEC


def simulate(rows, d=1):
    p = request(side=d).plan
    bars = []
    for i, (o, h, l, c, v) in enumerate(rows):
        if d < 0:
            o, h, l, c = 200 - o, 200 - l, 200 - h, 200 - c
        bars.append((T + i * 60, o, h, l, c, v))
    e = walk(
        p,
        100 + d * 2,
        0.01,
        bars,
        {},
        "swing",
        owner="system",
        order="capped",
        hours=72,
        funding_guard=True,
        premise=100,
        stage_rule="reserve",
        retest=True,
    )
    assert first_passive(np.array(bars), p, 100 + d * 2, 0.01) == (
        e["entry_time"] if e else None
    )
    return e


def depth(at=T * 1000 + 250):
    return dict(
        symbol="ETH",
        at=at,
        last=at - 5,
        snapshot=at - 500,
        changes=2,
        asks=[[100.01, 0.3], [100.02, 0.4], [100.07, 3]],
        bids=[[99.99, 0.5], [99.98, 0.5], [99.93, 4]],
    )


class Causal(unittest.TestCase):
    def test_limit_known_at_signal(self):
        a = np.array(
            [(T + t * 60, 1, 1, 1, 1, t + 20) for t in range(-15, 3)], dtype=float
        )
        self.assertAlmostEqual(limit(a, T), 0.6)
        a[15:, 5] = 0
        self.assertAlmostEqual(limit(a, T), 0.6)
        a[0:2, 5] = 0
        self.assertEqual(limit(a, T), 0)
        self.assertEqual(limit(a[2:], T), 0)
        a[0:2, 5] = 1
        a[14, 5] = float("nan")
        self.assertEqual(limit(a, T), 0)

    def test_trigger_then_retest(self):
        for d in (1, -1):
            r = simulate(
                [
                    (99.9, 100.6, 99.8, 100.5, 1),
                    (100.4, 100.5, 99.99, 100.1, 1),
                    (100, 100, 98, 99, 1),
                ],
                d,
            )
            self.assertEqual(r["entry_time"], T + 60)
            self.assertEqual(r["entry"], 100.0)
            self.assertEqual(r["reason"], "stop")

    def test_single_attempt(self):
        for bar in [
            (100, 100.2, 99.8, 99.9, 1),
            (100, 100.9, 99.9, 100.2, 1),
            (100, 102, 99.8, 101.9, 1),
            (100, 101, 98, 100.5, 1),
        ]:
            self.assertIsNone(
                simulate([bar, (100, 101, 99.9, 100.8, 1), (100, 100, 98, 99, 1)])
            )

    def test_no_entry_before_full_tick(self):
        self.assertIsNone(
            simulate(
                [(100, 101, 99.9, 100.9, 1)] + [(100.4, 101, 100.0, 100.1, 1)] * 14
            )
        )
        self.assertIsNone(
            simulate([(100, 101, 99.9, 100.9, 1), (100.4, 102, 100.2, 101.0, 1)])
        )

    def test_gap_counts(self):
        e = simulate([(100, 101, 99.9, 100.9, 1), (97, 100, 96, 100, 1)])
        self.assertEqual(e["reason"], "gap_stop")
        self.assertEqual(e["stress_overrun"], 1)

    def test_not_optimistic(self):
        e = simulate(
            [
                (100, 101, 99.9, 100.9, 1),
                (101, 103, 99.9, 100, 1),
                (100, 100, 98, 99, 1),
            ]
        )
        self.assertEqual(e["ambiguous"], 1)
        self.assertEqual(e["first"], 0)
        self.assertEqual(e["reason"], "stop")

    def test_retest_owner(self):
        with self.assertRaises(ValueError):
            walk(
                request().plan, 102, 0.01, [], {}, "swing", owner="manual", retest=True
            )
        with self.assertRaises(ValueError):
            walk(
                request().plan, 102, 0.01, [], {}, "swing", owner="system", retest=True
            )


class Observations(unittest.TestCase):
    def test_snapshot_and_replace(self):
        a = Depth("ETH")
        m = dict(
            instId="ETH-USDT-SWAP",
            ts="1000",
            action="snapshot",
            asks=[["101", "3", "1"]],
            bids=[["99", "1", "1"], ["0", "0.0", "0"]],
        )
        a.update(m)
        a.update(
            dict(
                m,
                ts="1020",
                action="update",
                asks=[["101", "1", "1"]],
                bids=[["99", "0", "0"], ["98", "2", "2"]],
            )
        )
        x = a.view(1030)
        self.assertEqual(x["asks"], [(101, 1)])
        self.assertEqual(x["bids"], [(98, 2)])
        a.update(dict(m, ts="1040"))
        self.assertEqual(a.view(1050)["bids"], [(99, 1)])
        with self.assertRaises(ValueError):
            a.view(1040)
        with self.assertRaises(ValueError):
            a.update(m)
        with self.assertRaises(ValueError):
            Depth("BTC").update(m)
        with self.assertRaises(ValueError):
            Depth("ETH").update(dict(m, action="update"))

    def test_archive_names(self):
        with self.assertRaises(ValueError):
            archive_name("../A", "2026-10-11", True)
        with self.assertRaises(ValueError):
            archive_name("A", "2026-02-31", True)

    def test_print_order(self):
        ticks = [[1000, 1, 100, 1], [1000, 2, 102, 3], [3000, 3, 98, 2]]
        r = dict(
            kind="entry",
            time=0,
            op=100,
            high=102,
            low=98,
            close=98,
            turnover=602,
            key="k",
            px=99,
        )
        verify_prints(r, ticks, 1)
        self.assertEqual(trigger(r, ticks, dict(side=1, entry=101)), 1000)
        self.assertEqual(trigger(dict(r, kind="stop"), ticks, dict(side=1)), 3000)
        with self.assertRaises(ValueError):
            verify_prints(r, ticks[::-1], 1)
        with self.assertRaises(ValueError):
            verify_prints(r, ticks, 10)

    def test_ask_bid(self):
        a = depth()
        self.assertAlmostEqual(sweep(a, 1, 0.5), 100.014)
        self.assertAlmostEqual(sweep(a, -1, 0.6), 99.9883333333)
        self.assertIsNone(sweep(a, 1, 0.8, 100.05))
        self.assertIsNone(sweep(a, -1, 20))
        with self.assertRaises(ValueError):
            validate(dict(a, bids=[[101, 1]]))


class Reserve(unittest.TestCase):
    def setUp(self):
        self.p = request().plan
        self.b = Budget(self.p.key, 2, 4, 300, verified=True)
        self.book = depth()

    def quote(self, b=None, book=None, owner="system", spec=SPEC, trigger=T * 1000):
        return inspect(
            self.p,
            b or self.b,
            spec,
            self.book if book is None else book,
            self.book["at"],
            trigger,
            owner=owner,
        )

    def test_size_and_risk(self):
        q = self.quote()
        self.assertEqual(q.qty, 0.7)
        self.assertLess(q.risk, self.b.risk)
        self.assertLess(q.margin, self.b.margin)
        self.assertLess(q.stop_test, self.p.stop)
        self.assertEqual(self.quote(b=replace(self.b, margin=40)).qty, 0.38)
        self.assertLess(self.quote(b=replace(self.b, risk=0.5)).qty, 0.4)
        self.assertIsNone(self.quote(spec=dict(SPEC, minSz="0.4")))

    def test_exact_tick_for_quantity_weighted_allowance(self):
        self.p = replace(self.p, entry=0.15971, stop=0.14109, target=0.1843)
        obs = dict(self.book, asks=[[0.1597, 103]], bids=[[0.1596, 281]])
        spec = dict(SPEC, tickSz="0.00001", ctVal="10", lotSz="1", minSz="1")
        q = self.quote(
            replace(self.b, qty=6, risk=1.15203638436, margin=9.6), book=obs, spec=spec
        )
        self.assertEqual(q.stop_test, 0.14073)
        self.assertEqual(q.qty, 4.0)
        self.assertAlmostEqual(q.risk, 0.77882856)

    def test_short_guard(self):
        self.p = request(side=-1).plan
        q = self.quote(b=replace(self.b, key=self.p.key))
        self.assertEqual(q.qty, 1)
        self.assertGreater(q.stop_test, self.p.stop)
        self.assertGreaterEqual(q.price, 99.95)

    def test_deny_unverified(self):
        for kwargs in [
            dict(owner="manual"),
            dict(role="protect"),
            dict(filled=0.01),
            dict(verified=False),
            dict(key="wrong"),
            dict(qty=float("inf")),
            dict(margin=0),
        ]:
            self.assertIsNone(self.quote(replace(self.b, **kwargs)))
        self.assertIsNone(self.quote(owner="manual"))

    def test_bad_depth(self):
        at = self.book["at"]
        for change in [
            dict(symbol="BTC"),
            dict(at=at - 50),
            dict(last=at),
            dict(last=at + 50),
            dict(snapshot=at - 2000, last=at - 1001),
            dict(asks=[]),
            dict(bids=[]),
            dict(asks=[[100.01, 0]]),
            dict(bids=[[100.02, 1]]),
            dict(bids=[[99.9, 0.001]]),
            dict(asks=[[100.1, 1]]),
        ]:
            self.assertIsNone(self.quote(book=dict(self.book, **change)))
        self.assertIsNone(self.quote(trigger=at + 10))
        self.assertIsNone(self.quote(trigger=T * 1000 - 1))
        self.assertIsNone(self.quote(book={}))
