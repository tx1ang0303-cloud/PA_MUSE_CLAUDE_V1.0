"""r3.2.1（用户 2026-11-30“批准 r3.2.1，取消今日熔断”）：ops/breaker_override.json 的 date 是今天（北京时间）时，熔断线到了也
照常开仓；过了当天自动失效；查不到平仓记录时照旧本轮不开新仓。"""
import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tg(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("trade_guard_r321", ROOT / "trade_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "BREAKER_OVERRIDE_FILE", tmp_path / "breaker_override.json")
    return mod


def _day(n=0):
    return (datetime.now(timezone(timedelta(hours=8))) + timedelta(days=n)).date().isoformat()


@pytest.mark.parametrize("profile,single,day,breaker", [
    ("macro_trend_3r", 4.835625, 14.5069, 23.21),
    ("legacy", 15.474, 69.63, 69.63),
])
def test_dynamic_breaker_and_entry_budgets_are_distinct(profile, single, day, breaker, tg, monkeypatch, tmp_path):
    import auto_trade_cycle as cycle
    ledger = tmp_path / "quota.json"
    ledger.write_text(json.dumps({"banked_pnl": -113.15}), encoding="utf-8")
    logs = []
    monkeypatch.delenv("PA_DAILY_LOSS_LIMIT_USDT", raising=False)
    monkeypatch.setenv("PA_ENTRY_PROFILE", profile)
    monkeypatch.setattr(cycle, "trade_guard", tg)
    monkeypatch.setattr(cycle, "log", logs.append)
    monkeypatch.setattr(cycle, "QUOTA_FILE", ledger)
    pnl = 0.0
    monkeypatch.setattr(tg, "daily_realized_pnl", lambda insts: pnl)
    assert cycle.refresh_quota(["X"]) == pytest.approx(386.85)
    assert cycle.risk_usdt_for(cycle.RISK_REF_FACTOR) == pytest.approx(single)
    assert cycle.day_risk_limit() == pytest.approx(day)
    assert tg.DAILY_LOSS_LIMIT == pytest.approx(breaker)
    assert f"标准单笔风险预算 {single:.2f} USDT" in logs[-1]
    assert f"日内新单风险预算 {day:.2f} USDT" in logs[-1]
    assert f"系统已实现盈亏熔断线 -{breaker:.2f} USDT" in logs[-1]
    for pnl, expected in [(-15, "ok"), (-(breaker - 0.01), "ok"), (-breaker, "tripped"), (None, "unknown")]:
        assert tg.breaker_status(["X"], logs.append) == expected
    monkeypatch.setenv("PA_DAILY_LOSS_LIMIT_USDT", "27.5")
    pnl = -27.49
    assert tg.breaker_status(["X"], logs.append) == "ok"
    pnl = -27.50
    assert tg.breaker_status(["X"], logs.append) == "tripped"


def test_override_only_for_today(monkeypatch, tg, tmp_path):
    logs = []
    f = tmp_path / "breaker_override.json"
    monkeypatch.setattr(tg, "daily_realized_pnl", lambda insts: -95.0)   # r3.10：熔断 90
    assert tg.breaker_status(["X"], logs.append) == "tripped"
    f.write_text(json.dumps({"date": _day(), "approved_message": "取消今日熔断"}), encoding="utf-8")
    assert tg.breaker_status(["X"], logs.append) == "ok" and "取消了今天的熔断限制" in logs[-1]
    f.write_text(json.dumps({"date": _day(-1)}), encoding="utf-8")
    assert tg.breaker_status(["X"], logs.append) == "tripped"
    monkeypatch.setattr(tg, "daily_realized_pnl", lambda insts: None)
    f.write_text(json.dumps({"date": _day()}), encoding="utf-8")
    assert tg.breaker_status(["X"], logs.append) == "unknown"
    assert tg.DAILY_LOSS_LIMIT == 90.0   # r3.10 A 档


def test_repo_override_file_format():
    d = json.loads((ROOT / "ops" / "breaker_override.json").read_text(encoding="utf-8"))
    assert {"date", "approved_message"} <= set(d) and len(d["date"]) == 10
