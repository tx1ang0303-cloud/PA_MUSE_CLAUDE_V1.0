"""2026-11-30 r2.9：规则突破单改挂交易所条件触发单（附带止损）；周期管理触发单；防护不误撤附带止损。
所有 OKX 调用都打桩，不连交易所。"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import pa_agent_bridge_live_soxl as bridge

ROOT = Path(__file__).resolve().parents[1]


# ── 桥接 ────────────────────────────────────────────────────────────────────

def test_trigger_cmd_uses_equals_for_negative_values():
    detail = {"side": "buy", "posSide": "long", "sz": 0.5, "entry_price": 70.5, "stop_loss_price": 70.1}
    cmd = bridge.build_trigger_entry_cmd("SOL-USDT-SWAP", detail)
    assert "--orderPx=-1" in cmd and "--slOrdPx=-1" in cmd     # 2026-11-30 实测：-1 不带等号会被当成选项
    assert "--triggerPx=70.5" in cmd and "--slTriggerPx=70.1" in cmd
    assert cmd[cmd.index("--ordType") + 1] == "trigger" and "--json" in cmd
    assert "-1" not in cmd


def test_parse_algo_id():
    assert bridge.parse_algo_id('[{"algoId": "123", "sCode": "0"}]') == "123"
    assert bridge.parse_algo_id('{"data": [{"algoId": "9"}]}') == "9"
    assert bridge.parse_algo_id('[{"algoId": "1", "sCode": "51000", "sMsg": "x"}]') is None
    assert bridge.parse_algo_id("Error: something") is None


def test_place_trigger_entry_with_fake_run():
    detail = {"side": "sell", "posSide": "short", "sz": 1, "entry_price": 70.1, "stop_loss_price": 70.5}
    assert bridge.place_trigger_entry("SOL-USDT-SWAP", detail,
                                      run=lambda cmd: '[{"algoId":"A7","sCode":"0"}]') == "A7"
    assert bridge.place_trigger_entry("SOL-USDT-SWAP", detail, run=lambda cmd: "Error") is None


# ── 周期 ────────────────────────────────────────────────────────────────────

@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "TRADE_JOURNAL", tmp_path / "trade_journal.jsonl")
    monkeypatch.setattr(cycle, "RULES_PENDING_FILE", tmp_path / "rules_pending.json")
    # 2026-11-30 r3.13 部署踩坑：漏了 RANGE_STATE_FILE，VM 上 _load_range() 读到真实的 range_state.json
    # （实盘 WLD 区间空单），_range_reserved_margin() 把它算进预留保证金，预留从 50 变 136.42，部署测试挂、自动回滚。
    monkeypatch.setattr(cycle, "RANGE_STATE_FILE", tmp_path / "range_state.json")
    monkeypatch.setattr(cycle, "RULES_USE_TRIGGER_ORDERS", True)
    return tmp_path


def test_sandbox_isolates_all_cycle_state_files(sandbox):
    # 回归：sandbox 必须把所有从 BASE 派生的状态文件都指到临时目录，否则 VM 上部署测试会读到真实的区间 / pending
    # 状态、随实盘挂单时挂时过（2026-11-30 r3.13：漏了 RANGE_STATE_FILE，WLD 区间单让预留从 50 变 136.42、部署回滚）。
    assert cycle.RANGE_STATE_FILE == sandbox / "range_state.json"
    assert cycle.RULES_PENDING_FILE == sandbox / "rules_pending.json"
    assert cycle._range_reserved_margin() == 0.0 and cycle._trigger_reserved_margin() == 0.0


def _log(tmp_path):
    p = tmp_path / "auto_trade.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


TRADE = {"symbol": "SOL", "outcome": "trade", "setup": "H2", "system": "crypto",
         "plan": {"order_direction": "做多", "entry_price": 70.5, "stop_loss_price": 70.1,
                  "take_profit_price": 70.9, "take_profit_price_2": 71.3, "estimated_win_rate": 60,
                  "trade_confidence": 60, "tier": "确认"}}
WAIT = {"symbol": "SOL", "outcome": "wait", "reason": "x", "system": "crypto"}


def test_guards_reserve_pending_trigger_margin(monkeypatch, sandbox):
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: 0.004)
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])
    monkeypatch.setattr(cycle, "all_positions", lambda: [{"posSide": "long", "pos": 1, "margin": 200.0}])
    monkeypatch.setattr(cycle, "usdt_avail", lambda: 1000.0)
    calls = []

    def fake_run(cmd, timeout=300):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="TRIGGER_ALGO_ID=A1\n", stderr="")
    monkeypatch.setattr(cycle, "run", fake_run)
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    dec = {"order_direction": "做多", "entry_price": 70.5, "stop_loss_price": 69.8,
           "take_profit_price": 71.9, "trade_confidence": 60}
    # 已用 200 + 未触发的触发单 260 + 新增 50 > 500（r3.3 总额度 500）：跳过
    assert cycle.guards_and_execute(sol, dec, sandbox / "d.json", 50.0, 25.0, "币-确认",
                                    trigger_entry=True, reserved_margin=260.0) is None
    assert not calls and "未触发的触发单 260.0" in _log(sandbox)
    r = cycle.guards_and_execute(sol, dec, sandbox / "d.json", 50.0, 25.0, "币-确认",
                                 trigger_entry=True, reserved_margin=0.0)
    assert r.stdout.startswith("TRIGGER_ALGO_ID")
    assert "--trigger-entry" in calls[0] and "--force-market" not in calls[0]
    row = json.loads((sandbox / "trade_journal.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["entry_mode"] == "trigger" and row["tier"] == "币-确认"


def test_register_places_trigger_once_and_replaces(monkeypatch, sandbox):
    placed, cancelled = [], []

    def fake_place(sym, st, reserved=0.0):
        placed.append((sym["symbol"], st["entry"], reserved))
        return f"A{len(placed)}", 50.0
    monkeypatch.setattr(cycle, "place_rule_trigger", fake_place)
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: cancelled.append((st.get("algo_id"), why)) or True)
    p = cycle.register_rule_setups([TRADE], now=1000.0)
    assert p["SOL-USDT-SWAP"]["algo_id"] == "A1" and p["SOL-USDT-SWAP"]["mode"] == "trigger"
    cycle.register_rule_setups([TRADE], now=1900.0)                      # 同一个计划：不重复挂
    assert len(placed) == 1
    eth = json.loads(json.dumps(TRADE))
    eth["symbol"] = "ETH"
    cycle.register_rule_setups([eth], now=1950.0)                        # 另一个币：额度算上 SOL 未触发的 50
    assert placed[-1] == ("ETH", 70.5, 50.0)
    new = json.loads(json.dumps(TRADE))
    new["plan"]["entry_price"] = 70.6
    p = cycle.register_rule_setups([new], now=2800.0)                    # 新形态：先撤旧单再挂新单
    assert cancelled == [("A1", "换成新形态")] and p["SOL-USDT-SWAP"]["algo_id"] == "A3"
    p = cycle.register_rule_setups([WAIT], now=3700.0)                   # 新一轮观望：撤
    assert "SOL-USDT-SWAP" not in p and cancelled[-1] == ("A3", "新一轮结论不是 trade")


def test_failed_placement_falls_back_to_polling(monkeypatch, sandbox):
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: (None, 0.0))
    st = cycle.register_rule_setups([TRADE], now=1000.0)["SOL-USDT-SWAP"]
    assert st["mode"] == "poll" and "algo_id" not in st
    assert "改为每轮检查" in _log(sandbox)


def test_cancel_failure_keeps_pending_for_retry(monkeypatch, sandbox):
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: ("A1", 50.0))
    cycle.register_rule_setups([TRADE], now=1000.0)
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: False)
    p = cycle.register_rule_setups([WAIT], now=1900.0)
    assert p["SOL-USDT-SWAP"]["cancel_reason"] == "新一轮结论不是 trade"   # 撤不掉：留着下一轮再撤
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: {"A1"})
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: True)
    cycle.process_rule_triggers(now=2000.0)
    assert cycle._load_pending() == {}


@pytest.mark.parametrize("ids, pos, live, now_off, kept, cancel, text", [
    ({"A1"}, None, 70.3, 60, True, False, None),                         # 还在等触发
    ({"A1"}, None, 70.3, 121 * 60, False, True, "没有触发，作废"),          # 过期（币确认单 120 分钟）：撤
    ({"A1"}, None, 70.05, 60, False, True, "形态失效"),                    # 触发前先到止损位：撤
    (set(), [{"posSide": "long", "pos": 1.0, "margin": 50, "cTime": 1030000}], 70.6, 60, False, False, "已触发成交"),
    (set(), [], 70.6, 60, False, False, "已不在交易所"),
    (None, None, 70.3, 121 * 60, True, False, None),                     # 查询失败：下一轮再看
])
def test_process_trigger_mode(monkeypatch, sandbox, verified_trigger, ids, pos, live, now_off, kept, cancel, text):
    if ids == set():
        verified_trigger("SOL-USDT-SWAP", "A1", "long", 1 if pos else 0, 1030000)
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: ("A1", 50.0))
    cycle.register_rule_setups([TRADE], now=1000.0)
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: ids)
    monkeypatch.setattr(cycle, "positions", lambda inst: pos)
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda inst: live)
    whys = []
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: whys.append(why) or True)
    cycle.process_rule_triggers(now=1000.0 + now_off)
    assert ("SOL-USDT-SWAP" in cycle._load_pending()) == kept
    assert bool(whys) == cancel
    if text:
        assert text in _log(sandbox) + " ".join(whys)


def test_flat_stocks_cancels_stock_triggers(monkeypatch, sandbox):
    cycle._save_pending({"SOXL-USDT-SWAP": {"symbol": "SOXL", "algo_id": "S1"},
                         "SOL-USDT-SWAP": {"symbol": "SOL", "algo_id": "C1"}})
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    cancelled = []
    monkeypatch.setattr(cycle, "_cancel_trigger",
                        lambda inst, st, why: cancelled.append((inst, st.get("algo_id"))) or True)
    cycle.flat_stocks_before_close(datetime(2026, 11, 30, 20, 50, tzinfo=timezone.utc))   # 美东 15:50
    assert cancelled == [("SOXL-USDT-SWAP", "S1")] and list(cycle._load_pending()) == ["SOL-USDT-SWAP"]


def test_trigger_switch_locked():
    assert cycle.RULES_USE_TRIGGER_ORDERS is True


# ── 防护：不误撤触发单附带的止损 ────────────────────────────────────────────────

def _load_tg():
    spec = importlib.util.spec_from_file_location("trade_guard_r29", ROOT / "trade_guard.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    return tg


def test_active_algos_never_lists_trigger_entries(monkeypatch):
    tg = _load_tg()
    monkeypatch.setattr(tg, "_okx_json", lambda *a, timeout=60: [
        {"algoId": "T1", "ordType": "trigger", "state": "live"},
        {"algoId": "S1", "ordType": "conditional", "state": "live", "slTriggerPx": "70.1"}])
    assert [a["algoId"] for a in tg.active_algos("SOL-USDT-SWAP")] == ["S1"]


def test_reconcile_keeps_attached_sl_matching_plan(monkeypatch, tmp_path):
    tg = _load_tg()
    monkeypatch.setattr(tg, "STATE_FILE", tmp_path / "trade_state.json")
    tg.save_state({"plans": {"SOL-USDT-SWAP|long|70.5": {
        "instId": "SOL-USDT-SWAP", "posSide": "long", "entry": 70.5, "sl": 70.1, "tp1": 70.9, "tp2": 71.3,
        "placed_at": "2026-11-30 01:00:00"}}})
    pos = [{"posSide": "long", "pos": "1", "avgPx": "70.5", "margin": "50", "cTime": "2000"}]
    algos = [{"algoId": "SL1", "posSide": "long", "slTriggerPx": "70.1", "sz": "1", "state": "live",
              "cTime": "1000"},    # 触发单附带的止损：创建时间早于开仓
             {"algoId": "OLD", "posSide": "long", "tpTriggerPx": "75", "sz": "1", "state": "live",
              "cTime": "500"}]     # 真正的旧仓止盈

    def okx_json(*args, timeout=60):
        if args[:2] == ("account", "positions"):
            return pos
        if args[:3] == ("swap", "algo", "orders"):
            return algos
        if args[:2] == ("swap", "orders"):
            return []
        if args[:2] == ("swap", "fills"):   # r3.1：系统开的仓（开仓成交带 tag=CLI）
            return [{"posSide": "long", "side": "buy", "tag": "CLI", "ts": "2000"}]
        return None
    calls = []
    monkeypatch.setattr(tg, "_okx_json", okx_json)
    monkeypatch.setattr(tg, "_okx", lambda *a, timeout=60: calls.append(a) or (True, ""))
    tg.reconcile_algos("SOL-USDT-SWAP", lambda m: None, 0.01)
    cancelled = [c[c.index("--algoId") + 1] for c in calls if c[:3] == ("swap", "algo", "cancel")]
    assert cancelled == ["OLD"]
