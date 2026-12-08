"""No market access or external dependencies required."""
import ast
import copy
from decimal import Decimal, localcontext
from functools import partial
from pathlib import Path
import unittest

from research.range_mtf import observe_mtf as observe_contract
from research.range_mtf_pool import (POOL, SYMBOLS, STOCK_SYMBOLS, CRYPTO_SYMBOLS,
                                     instrument, price_from_ticks, ticks)


observe_mtf = partial(observe_contract, symbol="SOXL-USDT-SWAP")


FIVE, FIFTEEN = 300_000, 900_000
T = 1_800_000_300_000  # Five minutes into a 15m interval.
STRICT = [(0, 0), (2, 3), (1, 2), (2, 3), (2, 4)]
WICKS = [(0, 1), (1, 3), (0, 2), (1, 3), (3, 4)]


def sample(path=STRICT, side="long"):
    step = FIVE // len(path)
    bars = []
    for i, (low, close) in enumerate(path):
        prices = (close, close + 2, low, close)
        if side == "short":
            prices = (-close, -low, -(close + 2), -close)
        bars.append([T - FIVE + i * step, *[(1_000 + p) / 100 for p in prices], 1])
    anchor = [T - FIVE, bars[0][1], max(b[2] for b in bars), min(b[3] for b in bars),
              bars[-1][4], len(bars)]
    return anchor, bars


def trend(levels):
    end = T // FIFTEEN * FIFTEEN
    return [[end - (3 - i) * FIFTEEN, p, p + 1, p - 1, p, 1]
            for i, p in enumerate(levels)]


class TestRangePool(unittest.TestCase):
    def test_matches_static_core_universe_without_importing_scheduler(self):
        src = Path(__file__).resolve().parents[1] / "auto_trade_cycle.py"
        wanted = {"POOL_STOCKS": "stock", "POOL_CRYPTO": "crypto"}
        expected = {}
        for node in ast.parse(src.read_text(encoding="utf-8-sig")).body:
            if not isinstance(node, ast.Assign):
                continue
            kind = wanted.get(getattr(node.targets[0], "id", None))
            if kind:
                for row in ast.literal_eval(node.value):
                    tick = format(Decimal(str(row["tick_sz"])), "f")
                    expected[row["inst"]] = dict(asset_type=kind, tick_size=tick)
        for sym, meta in POOL.items():
            self.assertEqual(expected.get(sym), meta)
        self.assertEqual(len(STOCK_SYMBOLS), 8)
        self.assertEqual(len(CRYPTO_SYMBOLS), 8)
        self.assertEqual(len(set(SYMBOLS)), 16)
        self.assertEqual(set(SYMBOLS), set(STOCK_SYMBOLS + CRYPTO_SYMBOLS))

    def test_symbol_must_be_explicit_and_in_core(self):
        a, _ = sample()
        with self.assertRaises(TypeError):
            observe_contract(a, None, asof_ms=T)
        for sym in (None, "BTC", "SOXL", "btc-usdt-swap", "BTC-USDT", "SPY-USDT-SWAP"):
            with self.subTest(symbol=sym), self.assertRaisesRegex(ValueError, "unsupported_symbol"):
                observe_contract(a, None, asof_ms=T, symbol=sym)

    def test_exact_ratio_independent_of_decimal_context(self):
        with localcontext() as ctx:
            ctx.prec = 3
            for p, tick, n in [("43123.7", "0.1", 431237), (".12345", ".00001", 12345),
                               ("6.225", "0.025", 249), ("12.75", "0.25", 51)]:
                self.assertEqual(ticks(p, tick), n)
                self.assertEqual(price_from_ticks(n, tick), float(p))
            for v in (True, 0, -1, "nan", "inf", "x", "10.001",
                      "10.00000000000000000000000000000000000001"):
                with self.subTest(price=v), self.assertRaises(ValueError):
                    ticks(v, "0.01")
            for bad_tick in (0, -1, False, "nan", None):
                with self.assertRaises(ValueError):
                    ticks(1, bad_tick)
            with self.assertRaises(ValueError):
                price_from_ticks(2**54 + 1, "1")

    def test_all_symbols_use_their_own_tick(self):
        for sym in SYMBOLS:
            tick = Decimal(instrument(sym)["tick_size"])
            a, minutes = sample()
            scale = lambda r: [r[0], *[str(Decimal(str(v)) * 100 * tick) for v in r[1:5]], r[5]]
            out = observe_contract(scale(a), None, bars_1m=list(map(scale, minutes)),
                                   asof_ms=T, symbol=sym)
            with self.subTest(symbol=sym):
                self.assertEqual(out["symbol"], sym)
                self.assertEqual(out["tick_size"], format(tick, "f"))
                self.assertEqual(out["asset_type"], "stock" if sym in STOCK_SYMBOLS else "crypto")
                s = out["sides"]["long"]
                self.assertEqual(s["quote"], float(1001 * tick))
                self.assertEqual(s["close_dist_ticks"], 4)
                self.assertEqual(s["tests_close_1m"], 2)
                self.assertTrue(s["eligible_strict_1m"])
                self.assertEqual(out["sides"]["short"]["quote"], float(1005 * tick))

    def test_contract_tick_applies_to_micro_window(self):
        r = [T - FIVE, 43000, 43010, 42999, 43000, 100]
        bars = [[r[0] + i * 60000, *r[1:]] for i in range(5)]
        bars[1][1] = 43000.01
        out = observe_contract(r, None, bars_1m=bars, symbol="BTC-USDT-SWAP", asof_ms=T)
        self.assertEqual(out["micro_status"]["1m"], "invalid_tick")
        self.assertIsNone(out["sides"]["long"]["eligible_close_1m"])


class TestRangeMTF(unittest.TestCase):
    def test_strict_and_close_mirror(self):
        for side, q in (("long", 10.01), ("short", 9.99)):
            a, bars = sample(side=side)
            before = copy.deepcopy((a, bars))
            out = observe_mtf(a, None, bars_1m=bars, asof_ms=T)
            self.assertEqual((a, bars), before)
            self.assertEqual(out["outcome"], "observe")
            self.assertEqual((out["anchor_ms"], out["asof_ms"], out["expires_ms"]),
                             (T - FIVE, T, T + FIVE))
            s = out["sides"][side]
            self.assertEqual((s["edge"], s["quote"]), (10.0, q))
            self.assertEqual(s["close_dist_ticks"], 4)
            for name in ("close", "strict"):
                self.assertEqual(s[f"tests_{name}_1m"], 2)
                self.assertIs(s[f"eligible_{name}_1m"], True)
                self.assertIsNone(s[f"eligible_{name}_15s"])
            self.assertFalse({"plan", "plans", "order_type", "size"} & (out.keys() | s.keys()))

    def test_close_can_count_a_wick_on_later_departure(self):
        for side in ("long", "short"):
            a, bars = sample(WICKS, side)
            s = observe_mtf(a, None, bars_1m=bars, asof_ms=T)["sides"][side]
            self.assertEqual((s["tests_close_1m"], s["tests_strict_1m"]), (2, 1))
            self.assertTrue(s["eligible_close_1m"])
            self.assertFalse(s["eligible_strict_1m"])

    def test_pairs_require_distinct_nonoverlapping_bars(self):
        a, bars = sample([(0, 3)] * 5)
        s = observe_mtf(a, None, bars_1m=bars, asof_ms=T)["sides"]["long"]
        self.assertEqual((s["tests_close_1m"], s["tests_strict_1m"]), (2, 0))
        a, bars = sample([(3, 3)] * 4 + [(0, 3)])
        s = observe_mtf(a, None, bars_1m=bars, asof_ms=T)["sides"]["long"]
        self.assertEqual(s["tests_close_1m"], 0)

    def test_anchor_close_controls_eligibility_only(self):
        a, bars = sample(STRICT[:-1] + [(1, 2)])
        s = observe_mtf(a, None, bars_1m=bars, asof_ms=T)["sides"]["long"]
        self.assertEqual(s["tests_close_1m"], 2)
        for key in ("eligible_base", "eligible_close_1m", "eligible_strict_1m"):
            self.assertIs(s[key], False)

    def test_empty_print_cannot_complete_a_pair(self):
        a, bars = sample()
        bars[1][-1] = 0
        s = observe_mtf(a, None, bars_1m=bars, asof_ms=T)["sides"]["long"]
        self.assertEqual((s["tests_close_1m"], s["tests_strict_1m"]), (1, 1))

    def test_parallel_windows_have_the_same_time_span(self):
        # The first four 15s bars form two touches within one 1m bar.
        a, fast = sample(WICKS + [(3, 4)] * 15)
        slow = []
        for i in range(0, 20, 4):
            b = fast[i:i + 4]
            slow.append([b[0][0], b[0][1], max(x[2] for x in b), min(x[3] for x in b),
                         b[-1][4], 4])
        out = observe_mtf(a, None, fast, slow, asof_ms=T)
        s = out["sides"]["long"]
        self.assertEqual(out["micro_status"], {"15s": "ok", "1m": "ok"})
        self.assertEqual((s["tests_close_15s"], s["tests_close_1m"]), (2, 1))
        self.assertIs(s["eligible_close_15s"], True)
        self.assertIs(s["eligible_close_1m"], False)
        bad = observe_mtf(a, None, fast, slow[1:], asof_ms=T)["sides"]["long"]
        self.assertIs(bad["eligible_close_15s"], True)
        self.assertIsNone(bad["eligible_close_1m"])

    def test_micro_failures_do_not_borrow_other_resolution(self):
        a, bars = sample()
        cases = [
            (None, "missing"), (bars[:-1], "incomplete"),
            (bars[::-1], "invalid_time"), ([bars[0]] + bars[:-1], "invalid_time"),
            (bars[:-1] + [[T, *bars[-1][1:]]], "invalid_time"),
            ([[v[0] - 60_000, *v[1:]] for v in bars], "invalid_time"),
            ([v + [0] for v in bars], "invalid_bar"),
            ([v[:-1] + [-1] for v in bars], "invalid_number"),
            ([v[:-1] + [0] for v in bars], "no_trades"),
            ([v[:2] + [11] + v[3:] for v in bars], "anchor_mismatch"),
        ]
        for bad, err in cases:
            with self.subTest(err=err):
                out = observe_mtf(a, None, bars_1m=bad, asof_ms=T)
                self.assertEqual(out["micro_status"], {"15s": "missing", "1m": err})
                s = out["sides"]["long"]
                self.assertIsNone(s["eligible_close_1m"])
                self.assertIsNone(s["tests_strict_1m"])
                self.assertTrue(s["eligible_base"])

    def test_trend_labels_without_a_filter(self):
        a, bars = sample()
        for levels, label in [([10, 11, 12], "up"), ([12, 11, 10], "down"),
                              ([10, 10, 12], "neutral")]:
            out = observe_mtf(a, trend(levels), bars_1m=bars, asof_ms=T)
            self.assertEqual(out["trend_15m"], label)
            self.assertEqual(out["sides"]["long"]["countertrend"], label == "down")
            self.assertEqual(out["sides"]["short"]["countertrend"], label == "up")
            self.assertTrue(out["sides"]["long"]["eligible_close_1m"])

    def test_in_progress_trend_candle_is_unavailable(self):
        a, bars = sample()
        future = trend([10, 11, 12])
        for b in future:
            b[0] += FIFTEEN
        out = observe_mtf(a, future, bars_1m=bars, asof_ms=T)
        self.assertEqual((out["trend_15m"], out["trend_status"]), ("unknown", "invalid_time"))
        self.assertIsNone(out["sides"]["long"]["countertrend"])
        self.assertTrue(out["sides"]["long"]["eligible_close_1m"])

    def test_invalid_anchor_or_timestamp(self):
        a, _ = sample()
        for t in (True, float(T), T // 1000, T + 1, T + FIVE, T - FIVE):
            with self.subTest(t=t), self.assertRaises(ValueError):
                observe_mtf(a, None, asof_ms=t)
        for pos, val in [(1, 10.001), (1, False), (1, 0), (2, 1),
                         (3, float("nan")), (4, float("inf")), (5, 0), (5, -1)]:
            bad = a[:]
            bad[pos] = val
            with self.subTest(pos=pos, val=val), self.assertRaises(ValueError):
                observe_mtf(bad, None, asof_ms=T)


if __name__ == "__main__":
    unittest.main()
