"""验证桥接信心、持仓去重、对冲禁止、执行记录和风险门槛。"""
from __future__ import annotations

import json
import types

import pytest

import auto_trade_cycle as cycle

SOXL = cycle.POOL_BY_SYMBOL["SOXL"]
PLAN = {
    "order_direction": "做多",
    "order_type": "限价单",
    "entry_price": 36.25,
    "stop_loss_price": 36.0,
    "take_profit_price": 36.75,
    "take_profit_price_2": 37.0,
}


def _forbidden(name):
    def _fail(*args, **kwargs):
        raise AssertionError(f"测试里意外调用了 {name}")
    return _fail


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "SELECTION_FILE", tmp_path / "selection.json")
    monkeypatch.setattr(cycle, "TRADE_JOURNAL", tmp_path / "trade_journal.jsonl")
    monkeypatch.setattr(cycle, "okx_json", _forbidden("okx_json"))
    monkeypatch.setattr(cycle, "run", _forbidden("run"))
    return tmp_path


def _log(tmp_path):
    p = tmp_path / "auto_trade.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


def _jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ── Tier 门槛 ────────────────────────────────────────────────────────────────

def test_thresholds_are_consistent():
    assert cycle.MIN_CONFIDENCE == 60
    assert cycle.TIER2_MIN_CONFIDENCE == 50
    # Tier 2b 合成单的标注信心要过得了桥接的最低信心校验
    assert cycle.TIER2B_SYNTH_CONFIDENCE >= cycle.TIER2_MIN_CONFIDENCE


# ── 对冲开关与执行意图记录（走真实的 guards_and_execute）───────────────────────

def _fake_guards(monkeypatch, *, positions):
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: 0.002)
    monkeypatch.setattr(cycle, "positions", lambda inst: positions)
    monkeypatch.setattr(cycle, "all_positions", lambda: positions)
    monkeypatch.setattr(cycle, "usdt_avail", lambda: 1000.0)
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])


def test_hedge_is_skipped_when_disabled(monkeypatch, sandbox):
    _fake_guards(monkeypatch, positions=[{"posSide": "short", "pos": 1.0, "margin": 20.0}])
    assert cycle.ALLOW_HEDGE is False
    # run() 仍是禁止调用的桩：只要走到桥接就会失败
    cycle.guards_and_execute(SOXL, dict(PLAN, trade_confidence=55), sandbox / "d.json",
                             50.0, 25.0, "Tier 2a")
    assert "对冲已关闭" in _log(sandbox)
    assert _jsonl(sandbox / "trade_journal.jsonl") == []


def test_execution_writes_journal(monkeypatch, sandbox):
    _fake_guards(monkeypatch, positions=[])
    calls = []

    def fake_run(cmd, timeout=300):
        calls.append(cmd)
        return types.SimpleNamespace(returncode=0, stdout="校验通过 下单完成", stderr="")

    monkeypatch.setattr(cycle, "run", fake_run)
    cycle.guards_and_execute(SOXL, dict(PLAN, trade_confidence=66), sandbox / "d.json",
                             SOXL["long_margin"], SOXL["short_margin"], "Tier 1")
    assert len(calls) == 1 and "--execute" in calls[0]
    assert calls[0][calls[0].index("--min-confidence") + 1] == str(cycle.MIN_CONFIDENCE)
    rows = _jsonl(sandbox / "trade_journal.jsonl")
    assert len(rows) == 1
    assert rows[0]["tier"] == "Tier 1"
    assert rows[0]["config_version"] == cycle.CONFIG_VERSION
    assert rows[0]["margin"] == SOXL["long_margin"]
    assert rows[0]["bridge_rc"] == 0


# ── 选标与最小风险 ───────────────────────────────────────────────────────────

def test_pick_uncorrelated_takes_one_per_group():
    ranked = [("SOXL", 0.09), ("NVDA", 0.08), ("TQQQ", 0.07), ("MSTR", 0.06),
              ("COIN", 0.05), ("TSLA", 0.04), ("PLTR", 0.03)]
    assert cycle.pick_uncorrelated(ranked, 3) == ["SOXL", "MSTR", "TSLA"]


def test_default_picks_are_uncorrelated():
    picks = cycle.DEFAULT_STOCK_PICKS[:cycle.MAX_SLOTS]
    assert len(picks) == cycle.MAX_SLOTS
    core_groups = {cycle.CORRELATION_GROUPS.get(s["symbol"], s["symbol"]) for s in cycle._CORE_STOCKS}
    # r3.8：名额 5 个，核心池只有 4 组——前 4 个分属不同组，第 5 个补同组的
    assert len({cycle.CORRELATION_GROUPS.get(n, n) for n in picks}) == min(len(picks), len(core_groups))
    assert all(n in {s["symbol"] for s in cycle._CORE_STOCKS} for n in picks)


def test_get_selection_applies_groups(monkeypatch, sandbox):
    amps = {"SOXL": 0.09, "NVDA": 0.08, "TQQQ": 0.07, "MSTR": 0.06,
            "COIN": 0.05, "TSLA": 0.04, "PLTR": 0.03, "QQQ": 0.02}
    monkeypatch.setattr(cycle, "in_us_session", lambda now_utc=None: True)
    monkeypatch.setattr(cycle, "fetch_amplitude", lambda inst: amps[inst.split("-")[0]])
    # r3.8：名额 5 个——4 个相关组各取 1 个，第 5 个按振幅补同组的（NVDA）
    assert [s["symbol"] for s in cycle.get_selection("stocks")] == ["SOXL", "MSTR", "TSLA", "PLTR", "NVDA"]
    saved = json.loads((sandbox / "selection.json").read_text(encoding="utf-8"))
    assert saved["selected"] == ["SOXL", "MSTR", "TSLA", "PLTR", "NVDA"]


def test_min_risk_pct_filters_tight_stops(sandbox):
    from brooks_rules import rule_market_quote_rejection
    def check(stop):
        return rule_market_quote_rejection(True, 100, stop, 101.2, 100,
                                           cycle.RULES_MAX_CHASE_R, min_stop_pct=cycle.MIN_RISK_PCT)
    assert cycle.MIN_RISK_PCT == pytest.approx(0.003)
    assert "距止损不足" in check(99.8)
    assert check(99.6) is None
