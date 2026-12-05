"""SOXL public-candle parity against a frozen, independent offline reference."""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import gzip
import json
from pathlib import Path
from unittest import TestCase

from research.range_mtf import observe_mtf
from research.range_mtf_cycle import aggregate, collect


FIXTURE = Path(__file__).parent / "fixtures" / "soxl_mtf_public.json.gz"
FIVE = 300_000
SYMBOL = "SOXL-USDT-SWAP"
BJT = timezone(timedelta(hours=8))
# 2026-12-02 13:05 BJT, the public 5m decision boundary.
EXAMPLE = 1_796_187_900_000


class TestPublicReplay(TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(FIXTURE, "rt", encoding="utf-8") as f:
            fixture = json.load(f)
        cls.intervals = fixture["intervals"]
        # Keep the original reference file unchanged. The pool adds metadata.
        for interval in cls.intervals:
            interval["inputs"]["symbol"] = SYMBOL
            interval["expected"].update(asset_type="stock", tick_size="0.01")
        cls.example = next(i for i in cls.intervals if i["inputs"]["asof_ms"] == EXAMPLE)
        cls.seconds = fixture["public_example_seconds"]

    def test_five_windows_match_frozen_reference(self):
        by_day, totals = Counter(), Counter()
        times = [i["inputs"]["asof_ms"] for i in self.intervals]
        self.assertEqual(times, sorted(set(times)))
        for interval in self.intervals:
            t = interval["inputs"]["asof_ms"]
            by_day[datetime.fromtimestamp(t / 1000, BJT).date().isoformat()] += 1
            with self.subTest(t=t):
                result = observe_mtf(**interval["inputs"])
                self.assertEqual(result, interval["expected"])
                for row in result["sides"].values():
                    totals.update(k for k, v in row.items() if k.startswith("eligible_") and v)
        self.assertEqual(by_day, {"2026-11-24": 6, "2026-11-25": 11, "2026-11-30": 23,
                                  "2026-12-01": 23, "2026-12-02": 23})
        self.assertEqual(totals, dict(eligible_base=152, eligible_close_15s=34,
                                      eligible_strict_15s=26, eligible_close_1m=5,
                                      eligible_strict_1m=2))

    def test_recoveries_visible_on_two_different_15s_pairs(self):
        inputs = self.example["inputs"]
        a, b, c, d = inputs["bars_15s"][:4]
        self.assertEqual([r[3] for r in (a, b, c, d)], [41.84, 41.85, 41.84, 41.85])
        self.assertEqual([r[4] for r in (a, b, c, d)], [41.85, 41.87, 41.86, 41.90])
        # One 1m candle compresses the two visits into the same range.
        self.assertEqual(inputs["bars_1m"][0][3:5], [41.84, 41.90])
        result = observe_mtf(**inputs)
        self.assertEqual(result["trend_15m"], "neutral")
        side = result["sides"]["long"]
        self.assertEqual(side["quote"], 41.85)
        self.assertEqual([side["tests_close_15s"], side["tests_strict_15s"],
                          side["tests_close_1m"], side["tests_strict_1m"]], [2, 1, 1, 1])
        self.assertTrue(side["eligible_close_15s"])
        self.assertFalse(side["eligible_strict_15s"])
        self.assertFalse(side["eligible_close_1m"])

    def test_offline_collector_has_only_closed_candles(self):
        bars = self.example["inputs"]
        seconds = [r for r in self.seconds if r[0] < EXAMPLE]
        # The pool collector now derives closed 15m bars from native 5m bars.
        anchors = [i["inputs"]["anchor"] for i in self.intervals
                   if EXAMPLE - 10 * FIVE <= i["inputs"]["anchor"][0] < EXAMPLE]
        data = {"1s": seconds, "1m": bars["bars_1m"], "5m": anchors}
        for k, size in (("bars_15s", 15), ("bars_1m", 60)):
            built = aggregate(seconds, size)
            self.assertEqual(len(built), len(bars[k]))
            for have, want in zip(built, bars[k]):
                self.assertEqual(have[:5], want[:5])
                self.assertAlmostEqual(have[5], want[5], places=7)

        def public_page(tf, end, count, *, symbol):
            self.assertEqual(symbol, SYMBOL)
            self.assertLessEqual(end, EXAMPLE)
            rows = [r for r in reversed(data[tf]) if r[0] < end][:count]
            # Standard history-candles response rows, newest first.
            return [[str(v) for v in r] + ["0", "0", "1"] for r in rows]

        result, used = collect(EXAMPLE, symbol=SYMBOL, fetch=public_page)
        expected = self.example["expected"]
        self.assertEqual({k: result[k] for k in expected}, expected)
        self.assertEqual(used, seconds)
        self.assertEqual(result["source_errors"], {})
        self.assertEqual(used[-1][0] + 1000, EXAMPLE)

    def test_following_public_prices_only_used_after_observation(self):
        result = observe_mtf(**self.example["inputs"])
        side = result["sides"]["long"]
        future = [r for r in self.seconds if EXAMPLE <= r[0] < result["expires_ms"]]
        self.assertEqual([r[0] for r in future], list(range(EXAMPLE, EXAMPLE + FIVE, 1000)))
        offsets = [next(r[0] - EXAMPLE for r in future if r[5] > 0 and r[3] <= limit)
                   for limit in (side["quote"], side["edge"])]
        # A public low can establish a price touch, but cannot prove an order filled.
        self.assertEqual(offsets, [111_000, 112_000])

    def test_example_quotes_follow_input_prices(self):
        inputs = deepcopy(self.example["inputs"])
        for bar in [inputs["anchor"], *inputs["trend_bars"],
                    *inputs["bars_15s"], *inputs["bars_1m"]]:
            bar[1:5] = [round(x + 1.27, 2) for x in bar[1:5]]
        expected = deepcopy(self.example["expected"])
        for side in expected["sides"].values():
            for name in ("edge", "quote"):
                side[name] = round(side[name] + 1.27, 2)
        self.assertEqual(observe_mtf(**inputs), expected)
