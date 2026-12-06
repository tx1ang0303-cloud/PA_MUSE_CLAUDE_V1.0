import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge
import pa_rules_run
import range_order_intent as intent
import rule_entry_trace as trace


OPEN = 1_700_000_000_000
INST = "SOL-USDT-SWAP"


def frame(tf, shift=0):
    bar = SimpleNamespace(ts_open=OPEN + shift, closed=True, close=70)
    return SimpleNamespace(timeframe=tf, bars=[bar])


def trade():
    return dict(symbol="SOL", system="crypto", outcome="trade",
                plan=dict(order_direction="做多", entry_price=70.5, stop_loss_price=69,
                          take_profit_price=75, tier="提前", signal_tf="15m"))


class TraceTest(unittest.TestCase):
    def use(self, ctx):
        self.addCleanup(ctx.__exit__, None, None, None)
        return ctx.__enter__()

    def setUp(self):
        tmp = Path(self.use(TemporaryDirectory()))
        self.events = tmp / "events.jsonl"
        self.db = tmp / "intent.db"
        self.use(patch.object(trace, "log_path", return_value=self.events))
        self.use(patch.dict(os.environ, PA_CRYPTO_ENABLED="true", PA_ENTRY_PROFILE="macro_trend_3r"))
        self.use(patch.multiple(cycle, RULES_PENDING_FILE=tmp / "pending.json", RANGE_STATE_FILE=tmp / "range.json",
                                SIGNAL_SOURCE="rules", MANUAL_BUSY=set(), SYSTEM_POS_INSTS=set(),
                                RULES_USE_TRIGGER_ORDERS=True, log=Mock()))
        self.use(patch.object(bridge, "record_plan"))
        self.use(patch.object(subprocess, "run", side_effect=AssertionError("external process forbidden")))
        self.use(patch.object(cycle, "_trigger_algo_detail", return_value=None))
        self.res = trade()
        trace.stamp(self.res, frame("1h"), frame("15m"))
        trace.prepare(self.res)

    def events_read(self):
        return list(map(json.loads, self.events.read_text(encoding="utf-8").splitlines()))

    def test_source_stamps_the_early_signal_bar_at_decision(self):
        with patch.object(pa_rules_run.brooks_rules, "decide", return_value=trade()), \
                patch.object(trace, "clock", return_value=OPEN / 1000 + 9999):
            res, = pa_rules_run.run(["SOL"], timeframe="1h", early_timeframe="15m",
                                    fetch=lambda s, tf: frame(tf, 5000000 if tf == "15m" else 0),
                                    closes=lambda *args: [70.5] * 25)
        self.assertEqual((res["bar_period"], res["bar_close_at"]), ("15m", OPEN / 1000 + 5900))
        self.assertEqual(res["decided_at"], OPEN / 1000 + 9999)
        self.assertEqual(res["k1_ts"], OPEN)

    def test_unknown_time_and_legacy_state_are_not_backfilled(self):
        res = trade()
        trace.stamp(res, frame("1h"), None)
        trace.prepare(res)
        row = self.events_read()[-1]
        self.assertIsNone(row["bar_close_at"])
        self.assertIsNone(row["signal_key"])
        trace.event({"algo_id": "123"}, "triggered")
        self.assertEqual(len(self.events_read()), 2)
        unclosed = frame("15m")
        unclosed.bars[0].closed = False
        trace.stamp(res, frame("1h"), unclosed)
        self.assertIsNone(res["bar_close_at"])

    def test_wait_does_not_duplicate_shadow_and_trade_rescans_keep_same_signal(self):
        trace.prepare(dict(trade(), outcome="reject"))
        res = dict(self.res, decided_at=self.res["decided_at"] + 8)
        trace.prepare(res)
        first, second = self.events_read()
        self.assertEqual(first["signal_key"], second["signal_key"])
        self.assertNotEqual(first["plan_key"], second["plan_key"])

    def test_paused_crypto_has_a_reason_and_cannot_submit(self):
        with patch.dict(os.environ, PA_CRYPTO_ENABLED="false"), patch.object(cycle, "place_rule_trigger") as send:
            self.assertEqual(cycle.register_rule_setups([self.res]), {})
        send.assert_not_called()
        skipped = self.events_read()[-1]
        self.assertEqual((skipped["stage"], skipped["reason"]), ("skipped", "crypto_paused"))

    def test_lifecycle_join_survives_persistence_without_exchange_ids(self):
        oid = "9876543210123456789"
        def place(sym, st, _reserved):
            detail = dict(trigger_client_id=st["trigger_client_id"], trigger_intent_db=cycle._trigger_intent_db(),
                          _entry_trace=json.loads(json.dumps(st["_entry_trace"])), side="buy", posSide="long",
                          sz=1, entry_price=70.5, stop_loss_price=69)
            body = [{"sCode": "0", "algoClOrdId": detail["trigger_client_id"], "algoId": oid}]
            self.assertEqual(bridge.place_trigger_entry(INST, detail, lambda cmd: json.dumps(body)), oid)
            return None, 3

        with patch.object(cycle, "place_rule_trigger", side_effect=place):
            cycle.register_rule_setups([self.res])
        st = cycle._load_pending()[INST]
        self.assertEqual(st["algo_id"], oid)
        parent = dict(posSide="long", state="effective", ordId="child", triggerTime=str(OPEN))
        child = dict(ordId="child", instId=INST, posSide="long", side="buy", state="filled",
                     accFillSz="1", cTime=str(OPEN + 1), fillTime=str(OPEN + 7))
        with patch.object(cycle, "_trigger_algo_row", return_value=parent), \
                patch.object(cycle, "okx_json", return_value=[child]), patch.object(cycle, "positions", return_value=None):
            self.assertFalse(cycle._trigger_is_resolved(INST, st))
            st = json.loads(json.dumps(st))
            self.assertFalse(cycle._trigger_is_resolved(INST, st))
        rows = self.events_read()
        self.assertEqual([r["stage"] for r in rows],
                         ["plan", "eligible", "attempt", "cli_dispatch", "submission_check", "triggered", "filled"])
        self.assertEqual(len({r["plan_key"] for r in rows}), 1)
        self.assertLessEqual(rows[3]["submit_at"], rows[3]["reply_at"])
        self.assertEqual(rows[3]["reason"], "accepted")
        self.assertEqual(rows[-2]["trigger_at"], OPEN / 1000)
        self.assertEqual(rows[-1]["last_fill_at"], (OPEN + 7) / 1000)
        self.assertIsNone(rows[-1]["first_fill_at"])
        raw = self.events.read_text(encoding="utf-8")
        for value in (oid, st["trigger_client_id"], "child", "_seen"):
            self.assertNotIn(value, raw)

    def test_send_timeout_has_no_receipt_and_does_not_release_intent(self):
        client = intent.prepare(self.db, prefix="mk")
        dec = dict(self.res, market_client_id=client, market_send_db=str(self.db))
        detail = dict(instId=INST, stop_loss_price=69)
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("mock", 1)):
            self.assertFalse(bridge.submit_rule_market_order([], detail, dec))
        self.assertEqual(intent.recover(self.db, client)[0], "sending")
        row = self.events_read()[-1]
        self.assertEqual((row["stage"], row["reason"], row["route"]), ("cli_dispatch", "unknown", "market"))
        self.assertIsNotNone(row["submit_at"])
        self.assertIsNone(row["reply_at"])

    def test_trace_io_failure_cannot_block_registration(self):
        with patch.object(trace, "log_path", side_effect=PermissionError), \
                patch.object(cycle, "RULES_USE_TRIGGER_ORDERS", False):
            pending = cycle.register_rule_setups([self.res])
        self.assertEqual(pending[INST]["mode"], "poll")
        self.assertEqual(cycle._load_pending()[INST]["entry"], 70.5)

    def test_first_fill_uses_complete_fills_not_position_creation_time(self):
        expected = {"child": (2.0, OPEN, OPEN + 500)}
        position = {"cTime": OPEN + 100, "pos": 2}
        rows = [dict(instId=INST, ordId="child", posSide="long", side="buy", fillSz=1,
                     tradeId=str(t), fillTime=OPEN + t) for t in (500, 20)]
        missing_time = dict(rows[1], ts=OPEN + 20, fillTime=None)
        for unavailable in (rows[:1], [rows[0], missing_time]):
            with patch.object(cycle, "okx_json", return_value=unavailable):
                cycle._entry_fills_owner(INST, "long", expected, position, trace=self.res)
            self.assertEqual(len(self.events_read()), 1)
        with patch.object(cycle, "okx_json", return_value=rows):
            cycle._entry_fills_owner(INST, "long", expected, position, trace=self.res)
        row = self.events_read()[-1]
        self.assertEqual(row["stage"], "first_fill_verified")
        self.assertEqual(row["first_fill_at"], (OPEN + 20) / 1000)

    def test_reused_plan_is_explicit_without_replacing_original(self):
        with patch.object(cycle, "RULES_USE_TRIGGER_ORDERS", False):
            cycle.register_rule_setups([self.res])
            new = dict(self.res)
            trace.prepare(new)
            pending = cycle.register_rule_setups([new])
        self.assertEqual(pending[INST]["_entry_trace"]["plan_key"], self.res["_entry_trace"]["plan_key"])
        self.assertEqual(self.events_read()[-1]["reason"], "same_pending")
