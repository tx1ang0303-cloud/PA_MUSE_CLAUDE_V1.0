import unittest
from dataclasses import replace

import numpy as np

from trend70_data import START
from wave71_audit import orders
from wave71_book import Book, run
from wave71_history import check as check_history
from wave71_rank import DAY, FOUR, Idea, blocks, check, midnight
from wave71_trade import Rule, Trade

P = Idea("A", "crypto", 1, "B", 1, START, START, 100, 98, 2.0, 0.3, 3, 12)
SPEC = {"ctVal": ".01", "tickSz": ".01", "minSz": "1", "lotSz": "1"}


def trade(p=P, rule=None):
    return Trade(p, rule or Rule(), 0.01, (100.0, 1.0, 1.0, 100.0))


def bar(t, o=100, h=101, l=99, c=100, v=1):
    return np.array([t, o, h, l, c, v], float)


def book():
    return Book({s: SPEC for s in "ABCDEFG"}, Rule())


def full(b):
    for i, s in enumerate("ABCDE"):
        b.admit(replace(P, s=s, score=1.0 + i))


class SwingRules(unittest.TestCase):
    def test_frozen(self):
        check()
        check_history()

    def test_no_midnight_leak(self):
        self.assertEqual(midnight(START - 1), START - DAY)
        self.assertEqual(midnight(START), START)

    def test_no_gap_candle(self):
        a = np.array([bar(START + 900 * i) for i in range(48) if i != 18])
        self.assertEqual(sum(len(x) for x in blocks(a, FOUR)), 2)

    def test_loss_trim_at_next_open(self):
        t = START + FOUR - 900
        h = trade()
        h.step(t, bar(t, l=98.4, c=98.6), 0)
        self.assertTrue(h.cut)
        self.assertEqual(h.q, 1.0)
        h.step(t + 900, bar(t + 900, 98.8, 99, 98.5, 98.7), 0)
        self.assertEqual((h.q, h.partial, h.stop), (0.5, 98.8, 98))

    def test_recovery_no_over_close(self):
        t = START + FOUR - 900
        h = trade()
        h.step(t, bar(t, l=98.4, c=98.6), 0)
        h.step(t + 900, bar(t + 900, 98.8, 105, 98.5, 103), 0)
        self.assertEqual((h.tag, h.q, h.x), ("recovery", 0, 104.0))
        self.assertGreater(h.cash, 0)

    def test_gap_overrides_scheduled_trim(self):
        t = START + FOUR - 900
        h = trade()
        h.step(t, bar(t, l=98.4, c=98.6), 0)
        h.step(t + 900, bar(t + 900, 96, 98, 95, 96), 0)
        self.assertEqual((h.tag, h.trim), ("gap_stop", ""))

    def test_hard_stop_first(self):
        h = trade()
        h.step(START, bar(START, h=109, l=97), 0)
        self.assertEqual((h.tag, h.tp, h.x), ("stop", 0, 98))

    def test_break_even_next_candle(self):
        h = trade()
        h.step(START, bar(START, h=103, c=102), 0)
        self.assertGreater(h.stop, h.e)
        t = START + 900
        h.step(t, bar(t, 102, 102, 99, 101), 0)
        self.assertGreaterEqual(h.cash, 0)
        self.assertEqual(h.tag, "protected")

    def test_can_lose_after_trigger(self):
        h = trade()
        h.step(START, bar(START, h=103, c=99), 0)
        h.step(START + 900, bar(START + 900, 99, 101, 98, 100), 0)
        self.assertEqual(h.tag, "gap_stop")
        self.assertLess(h.cash, 0)

    def test_carry_on_remainder(self):
        h = trade()
        h.step(START, bar(START, h=105, c=104), 0.1)
        self.assertEqual(h.carry, 0)
        t = START + 900
        h.step(t, bar(t, 104, 106, 103, 105), 0.001)
        self.assertAlmostEqual(h.carry, 0.052)
        self.assertGreaterEqual(h.pnl(h.stop), h.high * 0.5)

    def test_short_symmetric(self):
        h = trade(replace(P, side=-1, stop=102))
        h.step(START, bar(START, 100, 101, 95, 96), 0)
        x = h.stop
        t = START + 900
        h.step(t, bar(t, 96, 97, 94, 95), 0)
        self.assertLessEqual(h.stop, x)
        self.assertGreaterEqual(h.pnl(h.stop), 0.5 * h.high)
        h.step(t + 900, bar(t + 900, 95, 96, 90, 93), 0)
        self.assertEqual(h.gross, 6)

    def test_clock(self):
        h = trade(rule=Rule(timeout=60, bar=60))
        h.step(START, bar(START), 0)
        self.assertEqual((h.end, h.tag), (START + 60, "time"))

    def test_replace_pending(self):
        b = book()
        full(b)
        b.admit(replace(P, t=START + FOUR, s="F", m="stock", score=1.5))
        self.assertEqual(set(b.live), set("BCDEF"))
        b.expire(START + FOUR * 3)
        orders(b.log, 0)

    def test_never_replace_fill(self):
        b = book()
        full(b)
        b.live["A"].step(START, bar(START), 0)
        b.admit(replace(P, s="F", score=6))
        self.assertEqual(set(b.live), set("ACDEF"))
        b.admit(replace(P, s="A", score=7))
        self.assertEqual(b.reasons["held"], 1)

    def test_preserve_when_unaffordable(self):
        b = book()
        full(b)
        b.specs["F"] = {**SPEC, "ctVal": "100"}
        b.admit(replace(P, s="F", score=6))
        self.assertEqual(set(b.live), set("ABCDE"))

    def test_expiry_and_delay(self):
        a = np.array([bar(START + 900 * i) for i in range(96)])
        z = run(
            [P],
            {"A": (a, None)},
            {"A": SPEC},
            {"A": {}},
            Rule(delay=900),
            START,
            START + DAY,
        )
        self.assertEqual(z.reasons["missed"], 1)
        a[:, 1:5] = 99
        z = run(
            [P],
            {"A": (a, None)},
            {"A": SPEC},
            {"A": {}},
            Rule(delay=900),
            START,
            START + DAY,
        )
        self.assertEqual(z.log[-1]["t"], START + 2 * FOUR)

    def test_loss_freeze_includes_pending(self):
        b = book()
        full(b)
        data = {
            s: (
                np.array(
                    [
                        bar(START, 100, 101, 99, 100)
                        if s != "E"
                        else bar(START, 99, 99, 99, 99),
                        bar(START + 900, 80, 81, 79, 80),
                    ]
                ),
                None,
            )
            for s in b.live
        }
        idx = {s: 0 for s in b.live}
        rates = {s: {} for s in b.live}
        b.step(START, data, idx, rates, False)
        data["E"][0][1] = bar(START + 900, 99, 99, 99, 99)
        b.step(START + 900, data, idx, rates, False)
        self.assertTrue(b.frozen)
        self.assertEqual(b.reasons["daily"], 1)
        self.assertFalse(b.live)
