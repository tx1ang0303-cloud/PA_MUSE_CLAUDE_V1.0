"""Public OKX fixtures test pool collection and price precision. No exchange access."""
from decimal import Decimal
import gzip
import json
from math import gcd
from pathlib import Path
from unittest import TestCase

from research.range_mtf_cycle import aggregate, collect
from research.range_mtf_pool import POOL


HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures/range_mtf_pool_public.json.gz"
HISTORY = HERE.parent / "research/r4_0_1/profit_review/consolidated_history"


def decimal(x):
    return Decimal(str(x))


class TestPoolMarketReplay(TestCase):
    def test_public_market_at_one_closed_boundary(self):
        with gzip.open(FIXTURE, "rt", encoding="utf-8") as fp:
            fixture = json.load(fp)
        t = fixture["asof_ms"]
        self.assertEqual(t, 1_796_187_900_000)
        self.assertTrue(fixture["confirmed_only"])
        self.assertEqual(set(fixture["symbols"]), set(POOL))
        self.assertEqual(len(fixture["symbols"]), 16)
        for sym, data in fixture["symbols"].items():
            with self.subTest(symbol=sym):
                def page(tf, end, count, *, symbol):
                    self.assertEqual(symbol, sym)
                    self.assertLessEqual(end, t)
                    rows = [r for r in reversed(data[tf]) if r[0] < end][:count]
                    # Fixture stores the first six fields of confirmed public candles.
                    return [r + [0, 0, 1] for r in rows]

                obs, used = collect(t, symbol=sym, fetch=page)
                self.assertEqual(used, data["1s"])
                self.assertEqual([r[0] for r in used], list(range(t - 300_000, t, 1000)))
                self.assertEqual(obs["symbol"], sym)
                self.assertEqual(obs["outcome"], "observe")
                self.assertEqual(obs["tick_size"], POOL[sym]["tick_size"])
                self.assertEqual(obs["asset_type"], POOL[sym]["asset_type"])
                self.assertEqual(obs["source_errors"], {})
                self.assertEqual(obs["trend_status"], "ok")
                self.assertEqual(obs["micro_status"], {"1m": "ok", "15s": "ok"})
                anchor = data["5m"][-1]
                for size, native in ((60, data["1m"]), (300, [anchor])):
                    bars = aggregate(used, size)
                    self.assertEqual(len(bars), len(native))
                    for derived, original in zip(bars, native):
                        self.assertEqual(derived[:5], original[:5])
                        self.assertAlmostEqual(derived[5], original[5], places=7)
                for side, idx, sign in (("long", 3, 1), ("short", 2, -1)):
                    x = obs["sides"][side]
                    tick = decimal(POOL[sym]["tick_size"])
                    self.assertEqual(x["edge"], anchor[idx])
                    self.assertEqual(decimal(x["quote"]), decimal(anchor[idx]) + sign * tick)

    def test_ticks_against_public_five_minute_history(self):
        # Check every high, low, open and close. Also ensure the tick isn't
        # artificially finer than the smallest grid observed in this archive.
        for sym, meta in POOL.items():
            with self.subTest(symbol=sym):
                prices = set()
                with gzip.open(HISTORY / f"{sym}_5m.jsonl.gz", "rt", encoding="utf-8") as fp:
                    for row in map(json.loads, fp):
                        prices.update(row[1:5])
                tick = decimal(meta["tick_size"])
                self.assertGreater(len(prices), 1)
                units = []
                for val in prices:
                    p = decimal(val)
                    self.assertFalse(p % tick, (sym, p, tick))
                    units.append(int(p / tick))
                smallest = min(units)
                spacing = 0
                for n in units:
                    spacing = gcd(spacing, n - smallest)
                self.assertEqual(spacing, 1)
