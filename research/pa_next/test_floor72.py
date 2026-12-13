"""Protection boundaries, funding timing and infeasible trigger policies."""

import unittest
from dataclasses import replace

from floor72_guard import NextPrint
from floor72_safety import Feasible
from floor72_trade import Protected, Protection, check, fraction
from test_wave71 import P, bar
from trend70_data import START
from wave71_rank import FOUR


def slot(policy="stair", cls=Protected, d=1, **kw):
    p = replace(P, side=d, stop=100 - d * 2)
    return cls(p, Protection(policy=policy, **kw), 0.01, (100.0, 1.0, 1.0, 100.0))


class NetProtection(unittest.TestCase):
    def test_contract(self):
        check()
        with self.assertRaises(ValueError):
            Protection(policy="bogus")
        with self.assertRaises(ValueError):
            Protection(timeout=3600)

    def test_boundaries(self):
        self.assertIsNone(fraction("stair", 0.999, 2, 0.01))
        self.assertEqual(fraction("stair", 1, 2, 0.01), 0.25)
        self.assertEqual(fraction("stair", 2, 2, 0.01), 0.5)
        self.assertEqual(fraction("even", 2, 2, 0.01), 0.0)
        self.assertIsNone(fraction("strict", 0.019, 2, 0.01))
        self.assertEqual(fraction("strict", 0.02, 2, 0.01), 0.5)

    def test_not_intrabar(self):
        h = slot()
        h.step(START, bar(START, h=101.99, c=100.1), 0)
        self.assertGreater(h.high, 1)
        self.assertEqual((h.stop, h.closed_peak, h.activated), (98, 0, 0))

    def test_close_confirmation(self):
        h = slot()
        h.step(START, bar(START, h=101.9, l=98.1, c=101.5), 0)
        self.assertFalse(h.tag)
        self.assertEqual(h.activated, START + 900)
        self.assertGreaterEqual(h.pnl(h.stop), 0.25 * h.mark)
        t = START + 900
        h.step(t, bar(t, 101.3, 101.4, 99, 100), 0)
        self.assertGreaterEqual(h.cash, 0.25 * h.closed_peak)

    def test_original_is_preserved(self):
        h = slot("original")
        h.step(START, bar(START, h=101.9, c=101.5), 0)
        self.assertEqual((h.stop, h.activated), (98, 0))

    def test_even_under_slip(self):
        h = slot("even", slip=5, fee=19)
        h.step(START, bar(START, h=101.8, c=101.6), 0)
        self.assertGreaterEqual(h.pnl(h.stop * 0.9995), 0.0)
        self.assertLess(h.pnl((h.stop - 0.01) * 0.9995), 0.0)

    def test_short_stair(self):
        h = slot(d=-1, slip=5)
        h.step(START, bar(START, 100, 100.1, 98.1, 98.3), 0)
        first = h.stop
        t = START + 900
        h.step(t, bar(t, 98.2, 98.9, 96.3, 96.6), 0)
        self.assertLess(h.stop, first)
        self.assertGreaterEqual(h.pnl(h.stop * 1.0005), 0.5 * h.closed_peak)
        self.assertAlmostEqual(h.requested, 0.5 * h.closed_peak)

    def test_more_protective_prior_stop(self):
        h = slot("even")
        h.step(START, bar(START, 100, 105, 99, 104.6), 0)
        self.assertEqual(h.trim, "take")
        self.assertGreaterEqual(h.pnl(h.stop), h.high * 0.5)

    def test_missing_print_and_carry(self):
        h = slot()
        h.step(START, bar(START, c=100.9), 0.2)
        t = START + 900
        h.step(t, bar(t, v=0), 0.001)
        h.step(t + 900, bar(t + 900, 100.6, 101, 100, 100.4), 0.002)
        self.assertEqual(h.confirmed, t + 900)
        self.assertAlmostEqual(h.first_open, 0.6 - 200.6 * 0.0014 - 100.9 * 0.003)
        self.assertAlmostEqual(h.carry, 100.9 * 0.003)

    def test_no_next_quote_if_exit_immediate(self):
        h = slot()
        h.step(START, bar(START, h=109, c=108), 0)
        self.assertEqual((h.tag, h.closed_peak, h.next_peak), ("target", 0, 0))

    def test_rejection_preserves_prior(self):
        h = slot("original", Feasible)
        h.step(START, bar(START, h=103, c=99), 0)
        self.assertEqual((h.skipped, h.stop), (1, 98))
        h.step(START + 900, bar(START + 900, c=101), 0)
        self.assertGreater(h.stop, 100)

    def test_crossed_exit_once(self):
        h = slot("original", NextPrint, slip=5)
        h.step(START, bar(START, h=103, c=99), 0)
        self.assertEqual(h.due, START + 900)
        t = START + 900
        h.step(t, bar(t, v=0), 0.001)
        h.step(t + 900, bar(t + 900, 96, 100, 94, 98), 0.001)
        self.assertAlmostEqual(h.x, 96 * 0.9995)
        self.assertAlmostEqual(h.carry, 99 * 0.002)
        self.assertEqual((h.q, h.tag), (0, "exit_next"))
        with self.assertRaises(ValueError):
            h.step(t + 1800, bar(t + 1800), 0)

    def test_no_better_fill_on_rebound(self):
        h = slot("original", NextPrint, d=-1)
        h.step(START, bar(START, 100, 101, 97, 101), 0)
        t = START + 900
        h.step(t, bar(t, 98, 99, 95, 96), 0)
        self.assertEqual((h.x, h.tag), (98, "exit_next"))

    def test_reduced_size(self):
        h = slot("original", NextPrint)
        t = START + FOUR - 900
        h.step(t, bar(t, l=98.2, c=98.5), 0)
        h.step(t + 900, bar(t + 900, 98.7, 103, 98.4, 99), 0)
        self.assertEqual(h.q, 0.5)
        h.step(t + 1800, bar(t + 1800, 99, 100, 98, 99), 0.001)
        self.assertEqual((h.tag, h.q), ("exit_next", 0.0))
        self.assertAlmostEqual(h.gross, -1.15)
        self.assertAlmostEqual(h.carry, 0.0495)

    def test_no_loss_guarantee(self):
        h = slot("strict")
        h.step(START, bar(START, c=100.6), 0)
        h.step(START + 900, bar(START + 900, 98, 99, 96, 98), 0)
        self.assertLess(h.cash, 0)
        self.assertEqual(h.ledger()["active_loss"], 1)
        self.assertGreater(h.ledger()["shortfall"], 0)
