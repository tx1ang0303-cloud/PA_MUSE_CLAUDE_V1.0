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
            "plans": {"long": dict(PLAN_L), "short": dict(PLAN_S)},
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
    assert len([a for a in seen[0] if ":" in a]) == len(cycle.POOL_CRYPTO)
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

    def place(sym, plan, reserved=0.0):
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
    assert set(st[ETH]["orders"]) == {"long", "short"}                  # 不影响币
    cycle._save_range({k: {"orders": {"long": {"ord_id": k, "margin": 25.0}}, "filled": {}}
                       for k in ("BTC-USDT-SWAP", "SOL-USDT-SWAP", "XRP-USDT-SWAP")})   # 币已满 3 个
    assert ETH not in cycle.register_range_setups([_res("ETH")], now=1900.0)
    assert "个币在做区间" in _log(rsb)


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
