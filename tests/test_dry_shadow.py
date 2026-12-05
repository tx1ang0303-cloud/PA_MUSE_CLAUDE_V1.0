"""The preview can work with only a market calendar, core pools and rule parameters."""
import contextlib
import io
import json
import os
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import run_optimized_demo as launcher


def profile(tf, early=None, trend=None):
    return {"timeframe": tf, "early_timeframe": early, "trend_timeframe": trend, "stance": "均衡"}


class TestPreview(TestCase):
    def setUp(self):
        self.modes = ["stocks", "crypto"]
        self.enabled = True
        # No account, order, protection, cycle main or logging functions are available.
        self.cycle = SimpleNamespace(
            active_modes=lambda: self.modes,
            crypto_entries_enabled=lambda: self.enabled,
            MARKET_RULES={"stocks": profile("15m", trend="1d"),
                          "crypto4h": profile("4h", "1h"), "crypto": profile("1h", "15m")},
            _CORE_STOCKS=[{"symbol":"SOXL","tick_sz":0.01}],
            _CORE_CRYPTO=[{"symbol":"BTC","tick_sz":0.1}],
            SIGNAL_SOURCE="rules",
        )
        self.analyze = Mock(return_value=[{"outcome":"trade", "plan":{"entry_price":1}}])
        modules = {"auto_trade_cycle": self.cycle, "pa_rules_run": SimpleNamespace(run=self.analyze)}
        for ctx in (patch.dict(sys.modules, modules), patch.dict(os.environ)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def run_preview(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = launcher.main(["--dry-shadow"])
        self.assertEqual(self.cycle.SIGNAL_SOURCE, "rules")
        return status, json.loads(out.getvalue())

    def test_only_signal_calls(self):
        rc, result = self.run_preview()
        self.assertEqual(rc, 0)
        self.assertEqual(result["scope"], "core_signals_only")
        self.assertEqual(list(result["markets"]), ["stocks", "crypto4h", "crypto"])
        self.assertEqual(self.analyze.call_count, 3)
        for market, args in zip(result["markets"], self.analyze.call_args_list):
            self.assertEqual(args.kwargs, self.cycle.MARKET_RULES[market])
            self.assertEqual(args.args[0], ["SOXL:0.01"] if market == "stocks" else ["BTC:0.1"])

    def test_paused_crypto_and_off(self):
        self.enabled = False
        self.assertEqual(list(self.run_preview()[1]["markets"]), ["stocks"])
        self.modes = []
        self.analyze.reset_mock()
        self.assertEqual(self.run_preview()[1]["markets"], {})
        self.analyze.assert_not_called()

    def test_data_failure_is_visible(self):
        self.modes = ["stocks"]
        self.analyze.return_value = [{"outcome":"error","reason":"no data"}]
        rc, result = self.run_preview()
        self.assertEqual(rc, 1)
        self.assertEqual(result["error_count"], 1)
        self.assertEqual(result["markets"]["stocks"][0]["reason"], "no data")

    def test_normal_launcher_uses_scheduled_entrypoint(self):
        self.cycle.scheduled_main = Mock(return_value=3)
        self.assertEqual(launcher.main([]), 3)
        self.cycle.scheduled_main.assert_called_once_with()
        self.analyze.assert_not_called()
