"""Mirror, cutoff, cost, stale tape and calendar checks."""

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from opening_range import accept, calendar, examine
from opening_review import keep, verify_signal
from opening_study import economic
from payoff_study import ranking
from recent_inputs import END

OPEN = int(
    datetime(2026, 6, 15, 9, 30, tzinfo=ZoneInfo("America/New_York")).timestamp()
)


def bars(*tail, d=1):
    rows = [
        (100, 105, 90, 98),
        (98, 110, 97, 108),
        (108, 108, 99, 102),
        (102, 105, 101, 105),
        *tail,
    ]
    raw = []
    for i, (o, h, l, c) in enumerate(rows):
        if d < 0:
            o, h, l, c = 200 - o, 200 - l, 200 - h, 200 - c
        raw.append([OPEN + 900 * i, o, h, l, c, 3000])
    return np.array(raw, float)


def check(raw, owner="system", m="crypto", typical=0.4):
    return examine("BTC", m, 0.01, OPEN, OPEN + 22500, raw, typical, 1, owner=owner)


B = (110, 112, 109.4, 111.5)
NEXT = (111.4, 112.4, 111, 112)
PULL = (110, 111, 109.9, 110.9)
FAIL = (110, 110.1, 109.3, 109.4)


class Range(unittest.TestCase):
    def test_first_resolution_and_signed_verifier(self):
        for d in (1, -1):
            for moves in ((FAIL,), (B, PULL), (B, NEXT, PULL), (B, NEXT, FAIL)):
                z = bars(*moves, d=d)
                status, r = check(z)
                self.assertEqual(status, "eligible")
                self.assertEqual(r["side"], -d if moves[-1] == FAIL else d)
                self.assertEqual(r["strong"], int(len(moves) == 3))
                verify_signal(r, z, 0.01, OPEN + 23400)
                self.assertEqual(r["end"], OPEN + 900 * len(z))
                self.assertLessEqual(r["extreme_end"], r["end"])
                self.assertEqual(r["expiry"], r["end"] + 900)
                p = ranking(r, "floor")
                self.assertEqual(economic(p), keep(p, r, "cost"))

    def test_not_a_continuation_without_a_prior_outside_close(self):
        self.assertEqual(check(bars(PULL))[0], "untested")
        self.assertEqual(check(bars(PULL, PULL))[0], "eligible")

    def test_closed_bar_prefix(self):
        past = bars(B, NEXT, PULL)
        future = bars(B, NEXT, PULL, (101, 160, 1, 40))
        self.assertEqual(check(past), check(future))
        self.assertEqual(check(past[:-1])[0], "untested")

    def test_same_bar_collision(self):
        self.assertEqual(check(bars((105, 111, 89, 100), FAIL))[0], "both")

    def test_missing_or_zero_quote(self):
        a = bars(B, PULL)
        for i in [0, 4, 5]:
            for field in (0, 5):
                b = a.copy()
                b[i, field] = 0
                self.assertEqual(check(b)[0], "inactive")

    def test_minute_validity_only_system(self):
        with self.assertRaises(ValueError):
            check(bars(FAIL), owner="manual")
        with self.assertRaises(ValueError):
            check(bars(FAIL), owner="unknown")
        with self.assertRaises(ValueError):
            check(bars(FAIL), typical=0.0)

    def test_first_failed_payoff_consumes_attempt(self):
        self.assertEqual(check(bars((110, 118, 97, 99), FAIL))[0], "space")

    def test_no_lookahead_strong_second_bar(self):
        z = check(bars(B, PULL))[1]
        self.assertFalse(z["strong"])
        z = check(bars(B, NEXT, PULL))[1]
        self.assertTrue(z["strong"])
        self.assertTrue(accept(z, "agreement"))
        for label in (
            "width",
            "follow",
            "agreement",
            "union",
            "continuation",
            "rejection",
        ):
            self.assertEqual(accept(z, label), keep(ranking(z, "floor"), z, label))
        with self.assertRaises(ValueError):
            accept(z, "undefined")

    def test_range_boundary(self):
        small = check(bars(FAIL))[1]
        large = check(bars(FAIL), typical=0.3999)[1]
        self.assertEqual(small["small"], 1)
        self.assertEqual(large["small"], 0)
        self.assertFalse(accept(small, "width"))
        self.assertTrue(accept(large, "width"))

    def test_exact_midway_decimal(self):
        z = bars((110, 110.1, 109.7, 109.9))
        self.assertEqual(check(z)[0], "eligible")
        z[-1, 4] = 109.91
        self.assertEqual(check(z)[0], "untested")

    def test_censor_at_horizon_before_observing_exit(self):
        t = END - 7200
        a = bars(FAIL)
        a[:, 0] += t - OPEN
        self.assertEqual(
            examine("BTC", "crypto", 0.01, t, t + 22500, a, 0.4, 1, owner="system")[0],
            "censored",
        )

    def test_stock_session_cut_and_declared_market(self):
        z = bars(FAIL)
        row = check(z, m="stock")[1]
        self.assertEqual(row["exit_by"], OPEN + 22500)
        self.assertIsNone(
            examine("BTC", "stock", 0.01, OPEN, OPEN + 7200, z, 0.4, 1, owner="system")[
                1
            ]
        )

    def test_calendar(self):
        ny = ZoneInfo("America/New_York")
        times = {
            datetime.fromtimestamp(t, ny).strftime("%Y%m%d"): (t, end)
            for t, end in calendar()
        }
        for key in ("20250109", "20260703", "20250901", "20241225"):
            self.assertNotIn(key, times)
        for key in ("20241129", "20250703", "20261127"):
            a, b = times[key]
            self.assertEqual(b - a, 12600)
        for name, hr in (("20260306", 14), ("20260309", 13)):
            self.assertEqual(times[name][0] % 86400, hr * 3600 + 1800)
