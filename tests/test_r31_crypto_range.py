"""2026-11-30 r3.1：币也跑区间系统（24 小时），和币的顺势系统按标的互斥。所有 OKX 调用都打桩。"""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle

ROOT = Path(__file__).resolve().parents[1]
ETH = "ETH-USDT-SWAP"
SOXL = "SOXL-USDT-SWAP"


@pytest.fixture
def rsb(monkeypatch, tmp_path):
    monkeypatch.setenv("PA_RANGE_MODE", "fixed60")   # 本组回归验证既有固定窗口订单与对账路径
    for name, val in (("BASE", tmp_path), ("LOG", tmp_path / "auto_trade.log"),
                      ("TRADE_JOURNAL", tmp_path / "trade_journal.jsonl"),
                      ("RULES_PENDING_FILE", tmp_path / "rules_pending.json"),
                      ("RANGE_STATE_FILE", tmp_path / "range_state.json"),
                      ("RULES_SHADOW_LOG", tmp_path / "rules_shadow.jsonl")):
        monkeypatch.setattr(cycle, name, val)
    monkeypatch.setattr(cycle, "RANGE_ENABLED", True)
    monkeypatch.setattr(cycle, "RANGE_CRYPTO_ENABLED", True)
    return tmp_path


def _log(tmp_path):
    p = tmp_path / "auto_trade.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


PLAN_L = {"order_type": "区间单", "order_direction": "做多", "entry_price": 1640.0, "stop_loss_price": 1630.0,
          "take_profit_price": 1650.0, "take_profit_price_2": 1660.0, "expectancy_r": 0.05,
          "trade_confidence": 60, "estimated_win_rate": 60, "tier": "区间"}
PLAN_S = {"order_type": "区间单", "order_direction": "做空", "entry_price": 1660.0, "stop_loss_price": 1670.0,
          "take_profit_price": 1650.0, "take_profit_price_2": 1640.0, "expectancy_r": 0.05,
          "trade_confidence": 60, "estimated_win_rate": 60, "tier": "区间"}


def _res(symbol="ETH"):
    return {"symbol": symbol, "outcome": "trade", "reason": "区间测试",
            "plans": {"long": [dict(PLAN_L, range_tier="inner")], "short": [dict(PLAN_S, range_tier="inner")]},
            "range": {"high": 1662.0, "low": 1638.0, "height": 24.0}}


def test_crypto_range_switch_and_label_locked():
    assert cycle.RANGE_CRYPTO_ENABLED is True and cycle.RANGE_CRYPTO_TIER_LABEL == "币-区间"
    assert cycle._range_market(ETH) == "crypto" and cycle._range_market(SOXL) == "stocks"
    assert cycle._range_label(ETH) == "币-区间" and cycle._range_label(SOXL) == "股-区间"


def test_run_range_rules_for_crypto(monkeypatch, rsb):
    seen = []

    def fake_run(cmd, timeout=300):
        seen.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([dict(_res(), engine="brooks-v2", setup="区间")], ensure_ascii=False),
                       encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(cycle, "run", fake_run)
    res = cycle.run_range_rules("crypto")
    assert res[0]["system"] == "crypto_range" and res[0]["market"] == "crypto"
    assert seen[0][seen[0].index("--out") + 1].endswith("crypto_range.json")
    specs = seen[0][seen[0].index("--out") + 2:]
    assert specs == [f"{item['symbol']}:{item['tick_sz']}" for item in cycle.POOL_CRYPTO]
    row = json.loads((rsb / "rules_shadow.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["system"] == "crypto_range" and row["market"] == "crypto" and "币区间系统" in _log(rsb)


def test_crypto_orders_use_their_own_label(monkeypatch, rsb):
    seen = []
    monkeypatch.setattr(cycle, "guards_and_execute", lambda sym, dec, path, lm, sm, tier, **kw: seen.append(
        (tier, lm, sm, kw.get("range_entry"))) or SimpleNamespace(stdout="RANGE_ORD_ID=C1\n"))
    oid, margin = cycle.place_range_order(cycle.POOL_BY_SYMBOL["ETH"], dict(PLAN_L), 0.0)
    assert (oid, margin) == ("C1", 25.0) and seen == [("币-区间", 25.0, 12.5, True)]
    d = json.loads((rsb / "headless_out_eth_range" / "decision_summary.json").read_text(encoding="utf-8"))
    assert d["tier"] == "币-区间"


@pytest.fixture
def placer(monkeypatch):
    calls = {"placed": [], "cancelled": []}

    def place(sym, plan, reserved=0.0, weight=1.0):
        calls["placed"].append((sym["symbol"], plan["order_direction"]))
        return f"O{len(calls['placed'])}", (25.0 if plan["order_direction"] == "做多" else 12.5)
    monkeypatch.setattr(cycle, "place_range_order", place)
    monkeypatch.setattr(cycle, "_cancel_range_order",
                        lambda inst, o, why: calls["cancelled"].append(o.get("ord_id")) or True)
    monkeypatch.setattr(cycle, "_range_foreign", lambda inst, st, held, orders: (None, False))
    monkeypatch.setattr(cycle, "_sync_range", lambda inst, st, now: (st.setdefault("orders", {}),
                                                                     st.setdefault("filled", {}), ({}, []))[-1])
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst, hours=2: 0)
    return calls


def test_symbol_limit_is_per_market(rsb, placer):
    cycle._save_range({k: {"orders": {"long": {"ord_id": k, "margin": 25.0}}, "filled": {}}
                       for k in ("SOXL-USDT-SWAP", "TQQQ-USDT-SWAP", "NVDA-USDT-SWAP")})   # 股票已满 3 个
    st = cycle.register_range_setups([_res("ETH")], now=1000.0)
    assert set(st[ETH]["orders"]) == {"long", "short"}                  # 不影响币（r3.14：两头都挂）
    cycle._save_range({k: {"orders": {"long": {"ord_id": k, "margin": 25.0}}, "filled": {}}
                       for k in ("XRP-USDT-SWAP", "DOGE-USDT-SWAP", "AVAX-USDT-SWAP")})   # 币已满 3 个（用非主流，避开 r3.16 crypto_majors 相关组）
    assert ETH not in cycle.register_range_setups([_res("ETH")], now=1900.0)
    assert "个币在做" in _log(rsb)


def test_crypto_majors_allow_two_but_block_the_third():
    # r3.16（用户 2026-12-01“标准收紧”）：BTC/ETH/SOL 同组 crypto_majors，同向最多 2 个；非主流不受限
    assert cycle.CORRELATION_GROUPS["BTC"] == cycle.CORRELATION_GROUPS["ETH"] == cycle.CORRELATION_GROUPS["SOL"] == "crypto_majors"
    assert cycle._correlated_busy("ETH", set()) is None                                    # 没别的在做
    assert cycle._correlated_busy("ETH", {"BTC-USDT-SWAP"}) is None                         # 只有 1 个主流：还能加
    assert cycle._correlated_busy("ETH", {"BTC-USDT-SWAP", "SOL-USDT-SWAP"}) is not None     # 已有 2 个主流：第 3 个挡下
    assert cycle._correlated_busy("ETH", {"XRP-USDT-SWAP", "DOGE-USDT-SWAP"}) is None        # 非主流不算同组


def test_range_skips_coins_with_trend_pending(monkeypatch, rsb):
    cycle._save_pending({ETH: {"symbol": "ETH", "algo_id": "A1", "margin": 50.0}})
    reason, hard = cycle._range_foreign(ETH, {"orders": {}, "filled": {}}, {}, [])
    assert "顺势系统有待触发" in reason and hard


def test_trend_system_skips_coins_the_range_system_is_working(monkeypatch, rsb):
    cycle._save_range({ETH: {"orders": {"long": {"ord_id": "O1", "margin": 25.0}}, "filled": {}}})
    placed = []
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: placed.append(sym["symbol"]) or ("A1", 50.0))
    trade = {"symbol": "ETH", "outcome": "trade", "setup": "H2", "system": "crypto",
             "plan": {"order_direction": "做多", "entry_price": 1650.0, "stop_loss_price": 1640.0,
                      "take_profit_price": 1665.0, "take_profit_price_2": 1680.0, "tier": "确认"}}
    sol = json.loads(json.dumps(trade))
    sol["symbol"] = "SOL"
    sol["plan"].update(entry_price=70.5, stop_loss_price=70.1, take_profit_price=70.9, take_profit_price_2=71.3)
    pend = cycle.register_rule_setups([trade, sol], now=1000.0)
    assert ETH not in pend and placed == ["SOL"] and "区间系统正在做这个标的" in _log(rsb)


def test_us_wind_down_leaves_crypto_ranges_alone(monkeypatch, rsb):
    cycle._save_range({
        SOXL: {"orders": {"short": {"ord_id": "S1", "px": 38.39, "margin": 12.5}}, "filled": {"long": {"at": 1.0}}},
        ETH: {"orders": {"short": {"ord_id": "E1", "px": 1660.0, "margin": 12.5}}, "filled": {"long": {"at": 1.0}}}})
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [
        {"ordId": "S1" if inst == SOXL else "E1", "accFillSz": "0"}])
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 1.0, "margin": 25.0, "cTime": 1.0}])
    closed, cancelled = [], []
    monkeypatch.setattr(cycle.trade_guard, "close_position_market", lambda inst, side, log: closed.append(inst) or True)
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: cancelled.append(inst) or True)
    monkeypatch.setattr(cycle.trade_guard, "mark_owned", lambda *a: None)
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)
    cycle.manage_range_orders(now=datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc).timestamp())  # 美股时段
    assert closed == [SOXL] and cancelled == [SOXL]
    st = cycle._load_range()
    assert SOXL not in st and set(st[ETH]["orders"]) == {"short"} and "long" in st[ETH]["filled"]


def test_analysis_separates_crypto_range():
    spec = importlib.util.spec_from_file_location("analyze_r31", ROOT / "ops" / "analyze_data.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    rows = [{"system": "crypto_range", "outcome": "trade", "inst": ETH, "plan": None, "epoch": 1.0,
             "range": {"high": 1662.0, "low": 1638.0}}]
    assert an.rules_stats(rows, {}, {})["n"] == 0
    assert an.range_stats(rows)["ranges"] == 1
    src = (ROOT / "ops" / "analyze_data.py").read_text(encoding="utf-8")
    assert "币区间系统" in src and 'k != "币-区间"' in src


# ── 用户在手动操作的标的，系统不做（用户 2026-11-30 定）────────────────────────────────────

def _account(monkeypatch, positions=(), orders=(), algos=(), triggers=()):
    def okx_json(*args):
        if args[:2] == ("account", "positions"):
            return list(positions)
        if args[:2] == ("swap", "orders"):
            return list(orders)
        if args[:3] == ("swap", "algo", "orders"):
            return list(triggers) if "trigger" in args else list(algos)
        return {}
    monkeypatch.setattr(cycle, "okx_json", okx_json)
    monkeypatch.setattr(cycle.trade_guard, "is_system_order", lambda o: o.get("tag") in (None, "CLI"))
    monkeypatch.setattr(cycle.trade_guard, "_ours_algo", lambda a, inst, side: a.get("tag") in (None, "CLI"))


def test_manual_busy_detection_and_cooldown(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "MANUAL_BUSY_FILE", rsb / "manual_busy.json")
    owners = {SOXL: "manual", ETH: "system"}
    monkeypatch.setattr(cycle.trade_guard, "position_owner", lambda inst, q: owners[inst])
    _account(monkeypatch,
             positions=[{"instId": SOXL, "posSide": "short", "pos": "50", "cTime": "1", "avgPx": "38.4"},
                        {"instId": ETH, "posSide": "long", "pos": "1", "cTime": "1", "avgPx": "1650"}],
             orders=[{"instId": "TQQQ-USDT-SWAP", "tag": ""}, {"instId": "SOL-USDT-SWAP", "tag": "CLI"}],
             algos=[{"instId": "NVDA-USDT-SWAP", "posSide": "long", "tag": ""}],
             triggers=[{"instId": "BTC-USDT-SWAP", "posSide": "long", "tag": ""},
                       {"instId": "XRP-USDT-SWAP", "posSide": "long", "tag": "CLI"}])
    busy = cycle.manual_busy_insts(now=1000.0)
    assert busy == {SOXL, "TQQQ-USDT-SWAP", "NVDA-USDT-SWAP", "BTC-USDT-SWAP"}
    assert "系统暂停这个标的" in _log(rsb)
    _account(monkeypatch)                                              # 用户都撤了：30 分钟内还算在操作
    assert cycle.manual_busy_insts(now=1000.0 + 29 * 60) == busy
    assert cycle.manual_busy_insts(now=1000.0 + 31 * 60) == set() and "系统恢复交易" in _log(rsb)


def test_manual_busy_keeps_the_last_marks_when_queries_fail(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "MANUAL_BUSY_FILE", rsb / "manual_busy.json")
    (rsb / "manual_busy.json").write_text(json.dumps({SOXL: 900.0}), encoding="utf-8")
    monkeypatch.setattr(cycle, "okx_json", lambda *a: {})                # 全部查询失败
    assert cycle.manual_busy_insts(now=1000.0) == {SOXL}


def test_systems_skip_instruments_the_user_is_trading(monkeypatch, rsb, placer):
    monkeypatch.setattr(cycle, "MANUAL_BUSY", {ETH})
    cycle._save_range({ETH: {"orders": {"long": {"ord_id": "E1", "px": 1640.0, "margin": 25.0}}, "filled": {}}})
    state = cycle.register_range_setups([_res("ETH")], now=1000.0)
    assert ETH not in state and placer["cancelled"] == ["E1"] and not placer["placed"]   # 区间单撤掉、不挂新的
    cycle._save_pending({ETH: {"symbol": "ETH", "algo_id": "A1", "side": "long"}})
    dropped = []
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: dropped.append((inst, why)) or True)
    cycle.process_rule_triggers(now=1000.0)
    assert dropped == [(ETH, "用户在手动操作这个标的")] and cycle._load_pending() == {}
    trade = {"symbol": "ETH", "outcome": "trade", "setup": "H2", "system": "crypto",
             "plan": {"order_direction": "做多", "entry_price": 1650.0, "stop_loss_price": 1640.0,
                      "take_profit_price": 1665.0, "take_profit_price_2": 1680.0, "tier": "确认"}}
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: pytest.fail("不该挂单"))
    assert ETH not in cycle.register_rule_setups([trade], now=1000.0)
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    body = src[src.index("def main():"):]
    assert body.index("MANUAL_BUSY = manual_busy_insts()") < body.index('if SIGNAL_SOURCE == "rules":')


def test_untagged_stop_on_a_system_position_is_not_manual(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "MANUAL_BUSY_FILE", rsb / "manual_busy.json")
    monkeypatch.setattr(cycle.trade_guard, "position_owner", lambda inst, q: "system")
    _account(monkeypatch, positions=[{"instId": ETH, "posSide": "long", "pos": "1", "cTime": "1", "avgPx": "1650"}],
             algos=[{"instId": ETH, "posSide": "long", "tag": "", "slTriggerPx": "1630"}])   # 系统仓上没带 tag 的止损
    assert cycle.manual_busy_insts(now=1000.0) == set()


def test_busy_trigger_that_cannot_be_cancelled_is_still_resolved(monkeypatch, rsb, verified_trigger):
    verified_trigger(ETH, "A1", "long", 1, 2000)
    monkeypatch.setattr(cycle, "MANUAL_BUSY", {ETH})
    cycle._save_pending({ETH: {"symbol": "ETH", "algo_id": "A1", "side": "long", "expires": 9e9, "created": 1.0}})
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: False)   # 撤不掉：已经触发成交了
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: set())
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 1.0, "margin": 50.0, "cTime": 2000.0}])
    monkeypatch.setattr(cycle.trade_guard, "mark_owned", lambda *a: None)
    cycle.process_rule_triggers(now=1000.0)
    assert cycle._load_pending() == {} and "已触发成交" in _log(rsb)


# ── r3.2：每个市场合计最多 3 个标的（顺势 + 区间） ──────────────────────────────────────

def test_market_cap_counts_both_systems(monkeypatch, rsb, placer):
    monkeypatch.setattr(cycle, "MAX_SYMBOLS_PER_MARKET", 3)   # r3.8 起 5 个；这里验证两套系统合计（按原来 3 个的数据）
    monkeypatch.setattr(cycle, "SYSTEM_POS_INSTS", {"XRP-USDT-SWAP"})            # 顺势系统有 XRP 的仓（非主流；只留 1 个主流 SOL，不触发 crypto_majors 上限，隔离测市场上限）
    cycle._save_pending({"SOL-USDT-SWAP": {"symbol": "SOL", "algo_id": "A1"}})   # 顺势系统有 SOL 的待触发单
    cycle._save_range({"DOGE-USDT-SWAP": {"orders": {"long": {"ord_id": "X1", "margin": 25.0}}, "filled": {}}})
    assert cycle._system_active_insts("crypto") == {"XRP-USDT-SWAP", "SOL-USDT-SWAP", "DOGE-USDT-SWAP"}
    assert cycle._market_full(ETH) and not cycle._market_full("XRP-USDT-SWAP") and not cycle._market_full(SOXL)
    assert ETH not in cycle.register_range_setups([_res("ETH")], now=1000.0)   # 区间系统不加第 4 个币
    assert "合计上限" in _log(rsb) and not placer["placed"]
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: pytest.fail("不该挂单"))
    trade = {"symbol": "ETH", "outcome": "trade", "setup": "H2", "system": "crypto",
             "plan": {"order_direction": "做多", "entry_price": 1650.0, "stop_loss_price": 1640.0,
                      "take_profit_price": 1665.0, "take_profit_price_2": 1680.0, "tier": "确认"}}
    assert ETH not in cycle.register_rule_setups([trade], now=1000.0)           # 顺势系统也不加第 4 个币
    placed = []
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: True)          # 换新形态：旧触发单撤掉
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: placed.append(sym["symbol"]) or ("A2", 50.0))
    sol = json.loads(json.dumps(trade))
    sol["symbol"] = "SOL"
    sol["plan"].update(entry_price=70.6, stop_loss_price=70.1, take_profit_price=71.1, take_profit_price_2=71.6)
    cycle.register_rule_setups([sol], now=1900.0)                              # 已经在做的 SOL 换新形态：照常
    assert placed == ["SOL"]
