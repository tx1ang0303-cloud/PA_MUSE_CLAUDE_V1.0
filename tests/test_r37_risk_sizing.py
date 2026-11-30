"""2026-11-30 r3.7：按风险定仓位。用户原话：“总仓位不变的情况下，你可以动态调整每个标的的购买量，不再限制”“1%，批准r3.7”。
总额度 500 不变；确认单每单打到结构止损最多亏 1%（5 USDT），档位系数折算；保证金 = 能亏的钱 ÷ (杠杆 × 止损距离)，单笔不超过 200。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle

DEC = {"order_direction": "做多", "entry_price": 100.0, "stop_loss_price": 99.2, "take_profit_price": 101.0,
       "trade_confidence": 60}


def test_risk_margin_equalises_the_loss_at_the_stop():
    m, lev, risk, dist = cycle.risk_margin(DEC, True, cycle.RULES_MARGIN_FACTOR)          # 确认单
    assert risk == pytest.approx(5.0) and dist == pytest.approx(0.008)
    assert m * lev * dist == pytest.approx(5.0, rel=1e-3)                                 # 打到止损亏 5 USDT
    trial = cycle.risk_margin(DEC, True, cycle.RULES_TRIAL_MARGIN_FACTOR)                 # 试仓：四分之一
    assert trial[2] == pytest.approx(1.25)
    wide = cycle.risk_margin(dict(DEC, stop_loss_price=97.0), True, cycle.RULES_MARGIN_FACTOR)
    assert wide[0] * wide[1] * wide[3] == pytest.approx(5.0, rel=1e-3)                   # 止损宽：仓位小，亏损一样
    assert wide[0] * wide[1] < m * lev                                                    # 名义仓位更小
    assert cycle.risk_margin(dict(DEC, stop_loss_price=100.0), True, 0.5) is None
    assert cycle.MAX_TOTAL_MARGIN == 500.0


def test_single_trade_cap(monkeypatch):
    monkeypatch.setattr(cycle, "RISK_PER_TRADE_PCT", 1.0)                                 # 夸大风险：单笔被 200 封顶
    assert cycle.risk_margin(DEC, True, cycle.RULES_MARGIN_FACTOR)[0] == cycle.MAX_TRADE_MARGIN


def test_guards_use_the_risk_margin_and_no_per_instrument_cap(monkeypatch, tmp_path):
    for name, val in (("BASE", tmp_path), ("LOG", tmp_path / "auto_trade.log"),
                      ("TRADE_JOURNAL", tmp_path / "trade_journal.jsonl")):
        monkeypatch.setattr(cycle, name, val)
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: 0.004)
    monkeypatch.setattr(cycle, "lev_multiplier", lambda *a: 1.0)
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "short", "pos": 0.0, "margin": 160.0}])  # 已用 160 > 旧上限 150
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])
    monkeypatch.setattr(cycle, "all_positions", lambda: [])
    monkeypatch.setattr(cycle, "usdt_avail", lambda: 1000.0)
    calls = []
    monkeypatch.setattr(cycle, "run", lambda cmd, timeout=300: calls.append(cmd) or SimpleNamespace(
        returncode=0, stdout="TRIGGER_ALGO_ID=A1\n", stderr=""))
    sol = cycle.POOL_BY_SYMBOL["SOL"]
    r = cycle.guards_and_execute(sol, DEC, tmp_path / "d.json", 50.0, 25.0, "币-确认", trigger_entry=True, risk_factor=0.5)
    m = cycle.risk_margin(DEC, True, 0.5)[0]
    assert r.new_margin == pytest.approx(m)
    cmd = calls[0]
    assert float(cmd[cmd.index("--long-margin") + 1]) == pytest.approx(m)                 # 桥接拿到的是按风险算的保证金
    assert "按风险定仓" in (tmp_path / "auto_trade.log").read_text(encoding="utf-8")
    row = __import__("json").loads((tmp_path / "trade_journal.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["margin"] == pytest.approx(m) and row["risk_usdt"] == pytest.approx(5.0)
    assert "cap" not in sol


def test_market_execution_sizes_from_the_live_price():
    # 现价已越过入场价（追了 0.3 倍风险）：止损距离按现价算，打到止损照样只亏 5 USDT
    m, lev, risk, dist = cycle.risk_margin(DEC, True, 0.5, entry_px=100.24)
    assert dist == pytest.approx((100.24 - 99.2) / 100.24)
    assert m * lev * dist == pytest.approx(5.0, rel=1e-3)
    assert cycle.risk_margin(DEC, True, 0.5, entry_px=99.0)[3] == pytest.approx(0.008)   # 现价在止损错的一侧：不用
    assert cycle.risk_margin(DEC, True, 0.5, entry_px=None)[3] == pytest.approx(0.008)
