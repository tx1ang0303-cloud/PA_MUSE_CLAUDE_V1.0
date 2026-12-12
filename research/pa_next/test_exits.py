import unittest
from dataclasses import replace
from decimal import Decimal

from exits import path
from replay import hourly_bars
from sizing import size
from structure import STEP, Bar
from test_allocation import T, book, four, position, request


def tape(rows, side=1, owner="system", staged=True):
    bars = [
        Bar(T + i * STEP, o, h, l, c, True) for i, (o, h, l, c) in enumerate(rows, 1)
    ]
    if side == -1:
        bars = [
            Bar(r.end, 200 - r.open, 200 - r.low, 200 - r.high, 200 - r.close, True)
            for r in bars
        ]
    p = request(side=side).plan
    return path(p, bars, 0, {}, 0.01, staged, owner=owner)


class ExitCases(unittest.TestCase):
    def test_permissions(self):
        for owner in ("manual", "unknown", "mixed", ""):
            with self.assertRaises(ValueError):
                tape([(100, 105, 99, 104)], owner=owner)

    def test_ratcheting(self):
        for side in (-1, 1):
            e = tape(
                [
                    (100, 102.5, 99.1, 102),
                    (102, 103.5, 101, 103.2),
                    (103, 103, 100, 101),
                ],
                side,
            )
            self.assertEqual(e["updates"], 2)
            self.assertEqual(e["first_end"], T + STEP)
            self.assertEqual(e["exit_end"], T + 3 * STEP)
            self.assertGreater(side * (e["last_stop"] - e["stop"]), 0)
            self.assertGreater(e["net_r"], 0)
            self.assertEqual(e["reason"], "stop")

    def test_adverse_first(self):
        r = tape([(100, 106, 98, 105)])
        self.assertEqual(
            (r["reason"], r["first_end"], r["ambiguous"]), ("stop", None, 1)
        )

    def test_partials_charge_remaining(self):
        r = tape([(100, 104, 99.5, 103)])
        self.assertEqual(r["gross_r"], 3)
        self.assertAlmostEqual(r["fee_r"], 0.0007 * 203)
        self.assertEqual(r["updates"], 0)

    def test_no_backfill_after_intra_bar_reversal(self):
        r = tape([(100, 102.5, 99.2, 99.3), (95, 100, 94, 96)])
        self.assertLess(r["net_r"], -1)
        self.assertEqual(r["exit_end"], T + 1800)
        self.assertEqual(r["reason"], "stop")

    def test_original_remains_whole(self):
        r = tape([(100, 104, 99.5, 104)], staged=False)
        self.assertIsNone(r["first_end"])
        self.assertEqual(r["gross_r"], 4)

    def test_only_closed_hours(self):
        bars = [Bar(i * 900, 100, 100 + i, 99, 101, True) for i in range(1, 12)]
        h = hourly_bars(bars)
        self.assertEqual([b.high for b in h], [104, 108])
        self.assertEqual(hourly_bars(bars[:7]), h[:1])
        bars[2] = replace(bars[2], confirmed=False)
        with self.assertRaises(ValueError):
            hourly_bars(bars)

    def test_regular_hours(self):
        bars = [Bar(i * 900, 100, 100 + i, 99, 101, True) for i in range(1, 38)]
        h = hourly_bars(bars, [(6 * 900, 32 * 900)])
        self.assertEqual(len(h), 6)
        self.assertEqual(h[-1].end, 30 * 900)


class Sizing(unittest.TestCase):
    def test_lot_rounding_and_margin(self):
        s = book(position("ETH"))
        ans = size(
            s, 100, 99, 1, 0.1, 0.1, 0.1, 0.7, 2, 0.0014, 0.2, linear_verified=True
        )
        self.assertEqual(ans.units, Decimal("5.7"))
        self.assertEqual(ans.first + ans.remainder, ans.units)
        self.assertLessEqual(ans.stressed_loss, 2)
        self.assertLessEqual(ans.margin, 4)

    def test_missing_limits_or_insufficient_balance(self):
        for s in (book(), book(*four(), position("ARB"))):
            self.assertIsNone(size(s, 100, 99, 1, 1, 1, 1, 0.1, 2, 0.0014, 0.2))
            self.assertIsNone(
                size(s, 100, 99, 1, 1, 1, 1, 0.1, 2, 0.0014, 0.2, linear_verified=True)
            )
            self.assertIsNone(
                size(
                    s,
                    100,
                    99,
                    1,
                    1,
                    0.01,
                    0.01,
                    0.1,
                    2,
                    0.0014,
                    0,
                    linear_verified=True,
                )
            )

    def test_risk_cap_for_both_sides(self):
        for d in (-1, 1):
            ans = size(
                book(),
                100,
                100 - d,
                d,
                1,
                0.01,
                0.01,
                0.1,
                2,
                0.0014,
                0.2,
                linear_verified=True,
            )
            self.assertLess(ans.units, 2)
            self.assertLessEqual(ans.stressed_loss, 2)
            self.assertGreater(ans.first, 0)


if __name__ == "__main__":
    unittest.main()
