import unittest
from dataclasses import replace

import numpy as np

from trend70_account import account, size, stats
from trend70_data import LAST, RECENT, START, check_protocol
from trend70_path import path
from trend70_signals import Signal, drives, scan

S = Signal("X", "crypto", 1, "H2", 1, START - 14400, START, 100.0, 98.0, 1.0)
X = {"ctVal": "0.1", "lotSz": "1", "minSz": "1", "tickSz": ".01", "market": "crypto"}


def tape(*bars, fees=()):
    return np.array(
        [[START + i * 900, *row, 1.0] for i, row in enumerate(bars)], float
    ), np.array([[START + i * 900, r] for i, r in fees], float).reshape(-1, 2)


def run(*bars, fees=(), p=S, **options):
    return path(p, 0.01, tape(*bars, fees=fees), cap=START + len(bars) * 900, **options)


FLAT = (100, 101, 99, 100)
FAIL = (100, 104, 97, 102)
PROFIT = (100, 104, 99, 103)
DEF = (100, 100, 98.5, 98.6)


class Research(unittest.TestCase):
    def test_protocol(self):
        check_protocol()
        self.assertEqual(LAST - RECENT, 91 * 86400)

    def test_break_order(self):
        a = np.array(
            [[i * 14400, 100 + i, 102 + i, 99 + i, 101 + i, 1] for i in range(21)],
            float,
        )
        self.assertEqual(len(drives(a, 1)), 0)
        a[-1, 4] = 122
        self.assertEqual(list(drives(a, 1)), [20])
        a[-1, 5] = 0
        self.assertEqual(len(drives(a, 1)), 0)

    def test_two_legs(self):
        b = [START - 14400, 96, 110, 95, 108, 1]
        a = np.array(
            [
                b,
                [START, 103, 106, 99, 105, 1],
                [START + 3600, 105, 108, 103, 107, 1],
                [START + 7200, 102, 105, 98, 104, 1],
            ]
        )
        ps = list(scan("X", X, {("X", START): 1}, b, START, a, [100] * 4, 1, 4, 1))
        self.assertEqual([p.kind for p in ps], ["B", "H1", "H2"])
        self.assertEqual(ps[-1].stop, 97.99)
        self.assertEqual(ps[-1].t, START + 10800)
        a[-1, 3] = 94
        self.assertEqual(
            len(list(scan("X", X, {("X", START): 1}, b, START, a, [100] * 4, 1, 4, 1))),
            2,
        )

    def test_ambiguous(self):
        z = run(FAIL)
        self.assertEqual((z.tag, z.exit, z.tp), ("stop", 98, 0))

    def test_stop_no_chase(self):
        self.assertEqual(run((100.1, 102, 99, 101)).tag, "chase")
        self.assertEqual(run((99, 99.1, 97, 98)).tag, "invalid")

    def test_expiry(self):
        self.assertEqual(run(*[(99, 99, 99, 99)] * 4, PROFIT).tag, "expiry")

    def test_disallowed_pre_fill(self):
        self.assertEqual(run((97, 105, 96, 100)).tag, "invalid")

    def test_short(self):
        z = run((100, 101, 96, 97), (97, 98, 93, 94), p=replace(S, side=-1, stop=102))
        self.assertEqual((z.trim, z.tag, z.gross), ("take", "target", 4.5))
        self.assertAlmostEqual(z.net, 4.5 - 0.0014 * (100 + 95.5))

    def test_partial_and_funding(self):
        z = run(PROFIT, (103, 107, 102, 106), fees=[(0, 0.02), (1, 0.001)])
        self.assertEqual(z.trim, "take")
        self.assertAlmostEqual(z.carry, 0.5 * 103 * 0.001)
        self.assertAlmostEqual(z.gross, 4.5)

    def test_no_loosening(self):
        z = run(PROFIT, (103, 103, 97, 100))
        self.assertEqual(z.tag, "protected")
        self.assertGreaterEqual(z.floor, S.stop)
        self.assertGreaterEqual(z.net, 0)

    def test_stop_gap(self):
        z = run(FLAT, (93, 99, 92, 96), slip=5)
        self.assertEqual(z.tag, "gap_stop")
        self.assertAlmostEqual(z.exit, 93 * (1 - 0.0005))

    def test_prior_trim_recovery(self):
        bars = [FLAT] * 3 + [DEF, (98.6, 104, 98.2, 99), (99, 101, 98.5, 99)]
        z = run(*bars)
        y = run(*bars, recover=True)
        self.assertLess(z.net, 0)
        self.assertEqual(z.trim, "defense")
        self.assertEqual(y.tag, "recovered")
        self.assertAlmostEqual(y.gross, 0.8)
        self.assertGreater(y.net, 0)

    def test_guard_does_not_assume_no_gap(self):
        z = run(PROFIT, (93, 99, 92, 96))
        self.assertLess(z.net, 0)

    def test_loss_defense_deferred(self):
        z = run(*[DEF] * 4, (98.3, 98.7, 97, 98))
        self.assertEqual(z.trim, "defense")
        self.assertEqual(z.partial, 98.3)
        self.assertEqual(z.exit, 98)

    def test_contract_limits(self):
        self.assertIsNone(size(S, X, 500, 0, 0, 100))
        spec = {**X, "ctVal": ".001"}
        self.assertEqual(size(S, spec, 500, 0, 0, 200)[0], 200)
        self.assertIsNone(size(S, {**spec, "lotSz": "3"}, 500, 0, 0, 200))
        self.assertIsNone(size(S, spec, 500, 450, 0))
        self.assertIsNone(size(S, spec, 500, 0, 6.25))

    def test_shared_slots(self):
        ps = [
            replace(S, s=str(i), score=i, m="stock" if i % 2 else "crypto")
            for i in range(7)
        ]
        data = {p.s: tape(FAIL) for p in ps}
        trades, reject, curve = account(
            ps, data, {p.s: X for p in ps}, START, START + 3600
        )
        self.assertEqual([t["s"] for t in trades], list("65432"))
        self.assertEqual(reject["five"], 2)
        self.assertEqual(
            stats(trades, reject, curve, START, START + 3600)["maxslots"], 5
        )

    def test_pending_blocks_same_bar(self):
        ps = [replace(S, s=str(i), score=i) for i in range(6)]
        data = {p.s: tape((99, 99, 99, 99)) for p in ps}
        data["0"] = tape(PROFIT)
        trades, reject, _ = account(ps, data, {p.s: X for p in ps}, START, START + 900)
        self.assertFalse(trades)
        self.assertEqual(reject, {"five": 1, "expiry": 5})
