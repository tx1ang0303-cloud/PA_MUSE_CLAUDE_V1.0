"""Offline reference examples. Run from the root: python -m pytest tests/test_soxl_observer.py"""
import gzip
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import pa_headless_run  # noqa: F401  - common headless PA bootstrap
from pa_agent.data.base import KlineBar, normalize_kline_bar
from pa_agent.data.snapshot import build_analysis_frame
from range_structure import update_structure
from research.soxl_observer import observe_soxl

HISTORY = (Path(__file__).resolve().parents[1] / "research/r4_0_1/profit_review"
           / "consolidated_history/SOXL-USDT-SWAP_5m.jsonl.gz")


def sample(at_close):
    state = None
    bars = []
    with gzip.open(HISTORY, "rt") as fp:
        for t, o, h, l, c, v in map(json.loads, fp):
            if t + 300_000 > at_close:
                break
            bar = normalize_kline_bar(KlineBar(seq=0, ts_open=t, open=o, high=h, low=l,
                                              close=c, volume=v, closed=True))
            bars.append(bar)
            state = update_structure(state, [bar], tick=0.01)
    frame = build_analysis_frame(bars[-220:][::-1], 160, "SOXL", "5m", now_ms=at_close)
    return frame, state


class TestObserver(TestCase):
    @patch.dict(os.environ, {"PA_ENTRY_PROFILE": "macro_trend_3r", "PA_EQUATION_INCLUDE_COSTS": "1"})
    def test_frozen_edge_prices(self):
        # These two reference instants were independently checked in lean_signals.soxl_edge.
        for t, side, e, stop, targets in [
            (1795569000000, "short", 32.26, 32.46, [31.94, 31.78, 31.62]),
            (1795659000000, "long", 33.23, 33.04, [33.53, 33.68, 33.83]),
        ]:
            frame, state = sample(t)
            snapshot = json.dumps(state, sort_keys=True)
            out = observe_soxl(frame, state, tick=0.01, entries_allowed=True)
            self.assertEqual(out["outcome"], "observe")
            self.assertEqual(out["quotes"], {side: {"entry": e, "stop": stop, "targets": targets}})
            self.assertFalse({"plan", "plans", "order_type"} & out.keys())
            self.assertEqual(snapshot, json.dumps(state, sort_keys=True))

    def test_outside_session_and_stale_state(self):
        frame, state = sample(1795659000000)
        with patch("brooks_rules.decide_range", side_effect=AssertionError):
            for allowed, box in ((False, state), (True, None), (True, dict(state, last_ts=0)),
                                 (True, dict(state, status="suspended"))):
                out = observe_soxl(frame, box, tick=0.01, entries_allowed=allowed)
                self.assertEqual(out["quotes"], {})

    def test_reject_wrong_inputs(self):
        ready = SimpleNamespace(closed=True, ts_open=300_000)
        for sym, tf, bars, tick in [
            ("BTC", "5m", [ready], .01), ("SOXL", "1h", [ready], .01),
            ("SOXL", "5m", [SimpleNamespace(closed=False)], .01),
            ("SOXL", "5m", [ready, ready], .01), ("SOXL", "5m", [], .01),
            ("SOXL", "5m", [ready], float("nan")),
        ]:
            with self.assertRaises(ValueError):
                observe_soxl(SimpleNamespace(symbol=sym, timeframe=tf, bars=bars),
                             {}, tick=tick, entries_allowed=True)
