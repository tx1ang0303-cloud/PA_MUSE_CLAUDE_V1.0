"""2026-11-29 审查：auto_trade_cycle 的 Tier 门槛、对冲开关、Tier 2b（影子模式、reject 拦截）、
相关组选标、最小风险、执行意图记录。

不连 OKX、不跑 PA：trade_guard 用 conftest 里的空壳，其余外部调用全部打桩；
所有落盘路径都指向临时目录，绝不会写线上的 auto_trade.log / *.jsonl。
"""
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
    monkeypatch.setattr(cycle, "TIER2B_SHADOW_LOG", tmp_path / "tier2b_shadow.jsonl")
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


def _fake_pa(monkeypatch, tmp_path, *, outcome, conf):
    """模拟一轮 PA：写 decision_summary.json，run() 返回成功。"""
    out = tmp_path / "headless_out_soxl_live"
    out.mkdir(parents=True, exist_ok=True)
    if outcome == "trade":
        dec = dict(PLAN, trade_confidence=conf)
    else:
        dec = {"order_direction": None, "order_type": "不下单", "entry_price": None,
               "stop_loss_price": None, "take_profit_price": None,
               "take_profit_price_2": None, "trade_confidence": conf}
    (out / "decision_summary.json").write_text(json.dumps(
        {"stage2_terminal": {"outcome": outcome}, "stage2_decision": dec},
        ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(cycle, "run", lambda cmd, timeout=300: types.SimpleNamespace(
        returncode=0, stdout="", stderr=""))


def _fake_market(monkeypatch, executed):
    """行情与护栏打桩：多头背景、无持仓；桥接 dry-run 只模拟最低信心校验。"""
    stage1 = {"direction": "bullish", "trend_context": {"primary_direction": "bullish"},
              "support_levels": [36.25, 36.0], "resistance_levels": [36.8, 37.2]}
    s2dec = {"next_cycle_prediction": {"direction": "bullish", "cycle": "broad_channel"}}
    monkeypatch.setattr(cycle, "load_latest_record", lambda sym: (stage1, s2dec))
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "positions", lambda inst: [])

    def bridge_check(path, inst, sym, min_conf, long_margin, short_margin, force_market=False):
        data = json.loads(path.read_text(encoding="utf-8"))
        return data["stage2_decision"]["trade_confidence"] >= min_conf

    monkeypatch.setattr(cycle, "bridge_check", bridge_check)
    monkeypatch.setattr(cycle, "guards_and_execute",
                        lambda sym, dec, path, lm, sm, tier, **kw: executed.append((tier, lm, sm)))


# ── Tier 门槛 ────────────────────────────────────────────────────────────────

def test_thresholds_are_consistent():
    assert cycle.MIN_CONFIDENCE == 60
    assert cycle.TIER2_MIN_CONFIDENCE == 50
    # Tier 2b 合成单的标注信心要过得了桥接的最低信心校验
    assert cycle.TIER2B_SYNTH_CONFIDENCE >= cycle.TIER2_MIN_CONFIDENCE


@pytest.mark.parametrize("conf, tier", [(72, "Tier 1"), (60, "Tier 1"), (59, "Tier 2a"), (50, "Tier 2a")])
def test_tier_routing(monkeypatch, sandbox, conf, tier):
    executed = []
    _fake_pa(monkeypatch, sandbox, outcome="trade", conf=conf)
    _fake_market(monkeypatch, executed)
    cycle.trade_one(SOXL, "15m")
    assert [t for t, _, _ in executed] == [tier]
    factor = 1 if tier == "Tier 1" else cycle.TIER2_MARGIN_FACTOR
    assert executed[0][1] == pytest.approx(SOXL["long_margin"] * factor)


@pytest.mark.parametrize("conf", [49, 40, 30])
def test_below_tier2_floor_does_not_trade(monkeypatch, sandbox, conf):
    executed = []
    _fake_pa(monkeypatch, sandbox, outcome="trade", conf=conf)
    _fake_market(monkeypatch, executed)
    cycle.trade_one(SOXL, "15m")
    assert executed == []
    assert f"[{cycle.TIER2_MIN_CONFIDENCE}, {cycle.MIN_CONFIDENCE})" in _log(sandbox)


# ── Tier 2b ─────────────────────────────────────────────────────────────────

def test_tier2b_shadow_records_without_executing(monkeypatch, sandbox):
    executed = []
    _fake_pa(monkeypatch, sandbox, outcome="wait", conf=0)
    _fake_market(monkeypatch, executed)
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda inst: 36.30)
    monkeypatch.setattr(cycle, "bridge_check", _forbidden("bridge_check"))
    assert cycle.TIER2B_MODE == "shadow"
    cycle.trade_one(SOXL, "15m")
    assert executed == []
    # 影子模式不能留下计划文件，否则防护可能把它当成有效计划
    assert not (sandbox / "headless_out_soxl_live" / "decision_tier2b.json").exists()
    rows = _jsonl(sandbox / "tier2b_shadow.jsonl")
    assert len(rows) == 1
    assert rows[0]["plan"]["order_direction"] == "做多"
    assert rows[0]["plan"]["entry_price"] == 36.25
    assert rows[0]["config_version"] == cycle.CONFIG_VERSION


@pytest.mark.parametrize("outcome", ["reject", None])
def test_tier2b_skipped_unless_model_waited(monkeypatch, sandbox, outcome):
    executed = []
    _fake_pa(monkeypatch, sandbox, outcome=outcome, conf=0)
    _fake_market(monkeypatch, executed)
    monkeypatch.setattr(cycle.trade_guard, "live_price", _forbidden("live_price"))
    cycle.trade_one(SOXL, "15m")
    assert executed == []
    assert _jsonl(sandbox / "tier2b_shadow.jsonl") == []
    assert "Tier 2b 跳过" in _log(sandbox)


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
    assert cycle.MIN_RISK_PCT == pytest.approx(0.003)
    assert not cycle.plan_risk_ok({"entry_price": 100.0, "stop_loss_price": 99.8}, "X")
    assert cycle.plan_risk_ok({"entry_price": 100.0, "stop_loss_price": 99.6}, "X")
