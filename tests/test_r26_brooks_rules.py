"""2026-11-29 r2.6：Brooks 规则引擎（brooks_rules）、运行入口、周期影子模式、导出与回放。"""
from __future__ import annotations

import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import brooks_rules as br
import pa_rules_run
from pa_agent.ai import decision_nodes as dn
from pa_agent.ai import kline_features as kf
from pa_agent.ai import market_features as mf
from pa_agent.ai.decision_nodes import NodeFill, PreflightResult
from pa_agent.ai.market_features import HLCountState, MeasuredMoveCandidate
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame
from pa_agent.util import trade_metrics as tm

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def costs_on(monkeypatch):
    monkeypatch.setenv(tm.EQUATION_COSTS_ENV, "1")


def _frame(ohlc, ema=100.0, atr=0.5):
    """ohlc 按新到旧排列：[(open, high, low, close), ...]，bars[0] = K1。"""
    bars = tuple(KlineBar(seq=i + 1, ts_open=1.8e12 - i * 900000, open=o, high=h, low=l, close=c,
                          volume=1.0, closed=True) for i, (o, h, l, c) in enumerate(ohlc))
    n = len(bars)
    return KlineFrame(symbol="BTC", timeframe="15m", bars=bars,
                      indicators=IndicatorBundle(ema20=(ema,) * n, atr14=(atr,) * n), snapshot_ts_local_ms=1)


FILLER = [(100.0, 100.3, 99.7, 100.0)] * 30
# 多头：K4 是回撤起点（前高 101.5），K3 触发过 H1，K2 是回撤低点 99.6，K1 是阳线信号棒
LONG_BARS = [(100.0, 100.4, 99.9, 100.35), (100.2, 100.3, 99.6, 99.8), (100.5, 100.6, 99.7, 99.9),
             (100.8, 101.5, 100.6, 101.2)] + FILLER


def _feats(**kw):
    base = dict(barbwire_candidate=False, barbwire_score=0.0, spike_aftermath_hint="none",
                hl_count=HLCountState(1, 0, 3, None, "h1", "none", "K4-K1", 4, None),
                invalidation_long=None, invalidation_short=None, supports=(), resistances=(),
                measured_moves=(MeasuredMoveCandidate("leg_up", "x", 2.5, 103.0, "K4-K1"),))
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def judges(monkeypatch):
    """把 PA_Agent 的判断函数换成可控的假结果，只测引擎自己的决策逻辑。"""
    state = {"direction": "bullish", "ai": "AIL", "ai_reason": "判定为AIL（结构确认，强AIL）", "mom": "否",
             "sig_dir": "是", "sig_long": "否", "feats": _feats()}
    monkeypatch.setattr(dn, "check_preflight_data", lambda f: PreflightResult(True, "ok", None))
    monkeypatch.setattr(dn, "judge_direction", lambda f: (state["direction"], NodeFill("2.3", "是", "x", "K8-K1")))
    def fake_always_in(frame, *, strength_mode="legacy"):
        reason = state.get("structural_reason", state["ai_reason"]) if strength_mode == "structural" else state["ai_reason"]
        return NodeFill("2.4", "是" if state["ai"] else "否", reason, "K8-K1", branch=state["ai"])

    monkeypatch.setattr(dn, "judge_always_in", fake_always_in)
    monkeypatch.setattr(dn, "judge_momentum_strength", lambda f, direction="neutral": NodeFill(
        "2.5", state["mom"], "x", "K8-K1"))
    monkeypatch.setattr(dn, "judge_signal_bar_direction", lambda s, d, g: NodeFill(
        "9.2", state.get("sig_by_tf", {}).get(getattr(g.get(1), "tf", None), state["sig_dir"]), "x", "K1"))
    monkeypatch.setattr(dn, "judge_signal_bar_length", lambda s, g: NodeFill("9.3", state["sig_long"], "x", "K1"))
    monkeypatch.setattr(mf, "compute_simple_market_features", lambda f, **k: state["feats"])
    monkeypatch.setattr(kf, "compute_kline_geometry_features",
                        lambda f, **k: [SimpleNamespace(seq=1, tf=getattr(f, "timeframe", None))])
    return state


def test_constants_match_system():
    assert br.MIN_STOP_PCT == tm.MIN_STOP_DISTANCE_PCT == cycle.MIN_RISK_PCT
    assert br.MAX_RR == tm.MAX_TP1_RISK_REWARD_RATIO


@pytest.mark.parametrize("long", [True, False])
def test_macro_3r_is_scoped_and_preserves_prices(judges, monkeypatch, long):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    bars = [(100.0, 100.4, 99.9, 100.35), (100.2, 100.3, 98.5, 99.8),
            (100.5, 100.6, 99.7, 99.9), (100.8, 104.0, 100.6, 101.2)] + FILLER
    if not long:
        bars = [(200 - o, 200 - l, 200 - h, 200 - c) for o, h, l, c in bars]
        judges.update(direction="bearish", ai="AIS", ai_reason="强AIS",
                      feats=_feats(hl_count=HLCountState(0, 1, None, 3, "none", "l1", "K4-K1", None, 4)))
    kwargs = dict(tick=0.01, htf_4h_ma={"align_bull": long, "align_bear": not long},
                  htf_1d_ma={"above": long, "below": not long})
    result = br.decide(_frame(bars), **kwargs)
    assert result["outcome"] == "trade"
    plan = result["plan"]
    expected = (100.41, 98.49, 106.17) if long else (99.59, 101.51, 93.83)
    assert (plan["entry_price"], plan["stop_loss_price"], plan["take_profit_price"]) == expected
    assert plan["take_profit_price_2"] is None and plan["take_profit_price_3"] is None
    original = dict(plan)
    scoped = dict(apply_rr_cap_adjustment=False, tp1_rr_cap_override=3.0)
    assert tm.validate_order_trade_metrics(plan, **scoped) == []
    assert plan == original
    # Generic callers retain the 2R ceiling even with the macro tag present.
    errors = tm.validate_order_trade_metrics(dict(plan), apply_rr_cap_adjustment=False)
    assert any("exceeds maximum 2.00" in err for err in errors)
    beyond = dict(plan, take_profit_price=plan["take_profit_price"] + (0.01 if long else -0.01))
    assert any("exceeds maximum 3.00" in err for err in tm.validate_order_trade_metrics(beyond, **scoped))
    # Never discard validator errors based on their English wording.
    failure = "trader equation: other condition exceeds maximum"
    monkeypatch.setattr(tm, "validate_order_trade_metrics", lambda *a, **kw: [failure])
    rejected = br.decide(_frame(bars), **kwargs)
    assert rejected["outcome"] == "reject" and failure in rejected["reason"]


@pytest.mark.parametrize("changes", [
    {"entry_profile": "legacy"}, {"entry_profile": "range_net_rr"}, {"order_type": "限价单"},
    {"runner": True}, {"stop_stages": [99.5]}, {"pullback": True},
    {"take_profit_price_2": 104}, {"take_profit_price_3": 105}, {"order_direction": "unknown"},
    {"stop_loss_price": float("nan")}, {"take_profit_price": float("inf")},
    {"stop_loss_price": 101}, {"estimated_win_rate": 1},
])
def test_macro_cap_preserves_non_rr_safeguards(changes):
    plan = dict(entry_profile="macro_trend_3r", order_type="突破单", order_direction="做多",
                entry_price=100, stop_loss_price=99, take_profit_price=103, estimated_win_rate=31)
    plan.update(changes)
    assert tm.validate_order_trade_metrics(plan, apply_rr_cap_adjustment=False, tp1_rr_cap_override=3.0)


def test_macro_cap_disallows_arbitrary_caps_and_stop_adjustment():
    plan = dict(entry_profile="macro_trend_3r", order_type="突破单", order_direction="做多",
                entry_price=100, stop_loss_price=99, take_profit_price=103, estimated_win_rate=31)
    assert tm.validate_order_trade_metrics(plan, apply_rr_cap_adjustment=False, tp1_rr_cap_override=4.0)
    assert tm.validate_order_trade_metrics(plan, tp1_rr_cap_override=3.0)
    assert plan["stop_loss_price"] == 99


def test_win_prob_and_equation():
    assert br.win_prob(1.0) == pytest.approx(0.6) and br.win_prob(2.0) == pytest.approx(0.4)
    assert br.win_prob(1.5) == pytest.approx(0.5) and br.win_prob(3.0) == pytest.approx(0.4)
    # 止损 1%、1R、60%：盈利成本 0.08%、亏损成本 0.12%（突破单吃单入场）→ +0.104R
    assert br.equation(0.6, 1.0, 0.01) == pytest.approx(0.6 * (1 - 0.08) - 0.4 * (1 + 0.12))


def test_h2_long_plan(judges):
    res = br.decide(_frame(LONG_BARS), tick=0.1)
    assert res["outcome"] == "trade" and res["setup"] == "H2"
    p = res["plan"]
    assert (p["order_type"], p["order_direction"]) == ("突破单", "做多")
    assert p["entry_price"] == 100.5             # K1 高点 100.4 + 1 跳
    assert p["stop_loss_price"] == 99.5          # 回撤低点 99.6 − 1 跳
    assert p["take_profit_price"] == 101.5       # 测试前高（回撤起点 K4），正好 1R
    assert p["take_profit_price_2"] == 103.0     # 等距目标（比 2 倍 TP1 距离更远）
    assert p["estimated_win_rate"] == 60 and p["expectancy_r"] > 0
    assert [c["node"] for c in res["checks"]][:3] == ["2.3", "2.4", "2.5"]


def test_first_entry_structural_strength_only_controls_balanced_first_entries(judges, monkeypatch):
    judges.update(ai_reason="弱AIL", structural_reason="强AIL", mom="是")
    frame = _frame(LONG_BARS)
    # High enough for a runner if the new H1-only label leaks into normal pricing.
    frame = replace(frame, bars=(replace(frame.bars[0], volume=2.0), *frame.bars[1:]))
    monkeypatch.setattr(br, "FIRST_ENTRY_STRENGTH_MODE", "legacy")
    second_entry = br.decide(frame, tick=0.1, stance="均衡")
    assert second_entry["setup"] == "H2" and second_entry["outcome"] == "trade"
    monkeypatch.setattr(br, "FIRST_ENTRY_STRENGTH_MODE", "structural")
    assert br.decide(frame, tick=0.1, stance="均衡") == second_entry

    judges["feats"] = _feats(hl_count=HLCountState(0, 0, None, None, "none", "none", "K4-K1", 4, None))
    monkeypatch.setattr(br, "FIRST_ENTRY_STRENGTH_MODE", "legacy")
    assert br.decide(frame, tick=0.1, stance="均衡")["outcome"] == "wait"
    monkeypatch.setattr(br, "FIRST_ENTRY_STRENGTH_MODE", "structural")
    assert br.decide(frame, tick=0.1, stance="激进")["outcome"] == "wait"
    first = br.decide(frame, tick=0.1, stance="均衡")
    assert first["outcome"] == "trade" and first["setup"] == "H1"
    assert not first["plan"]["runner"]
    assert any(check["node"] == "2.4.H1L1" and check["answer"] == "是" for check in first["checks"])
    judges["mom"] = "否"
    assert br.decide(frame, tick=0.1, stance="均衡")["outcome"] == "wait"


def test_h1_needs_strong_momentum(judges):
    judges["feats"] = _feats(hl_count=HLCountState(0, 0, None, None, "none", "none", "K4-K1", 4, None))
    assert br.decide(_frame(LONG_BARS), tick=0.1)["reason"].startswith("H1 只在强 Always In 且惯性强时做")
    judges["mom"] = "是"
    assert br.decide(_frame(LONG_BARS), tick=0.1)["setup"] == "H1"
    judges["ai_reason"] = "判定为AIL（结构弱/回撤深，弱AIL）"        # 近端弱：H1 不做
    assert "H1 只在强 Always In" in br.decide(_frame(LONG_BARS), tick=0.1)["reason"]


@pytest.mark.parametrize("reason", ["判定为AIL（结构弱/回撤深，弱AIL）", "（仅背景确认，近端未共振，弱AIL）"])
def test_h2_allowed_in_weak_always_in(judges, reason):
    # 规则书 §2.4：弱 Always In 时“优先等待……二次入场”——H2 正是第二次入场；回撤中近端投票中性也可以
    judges.update({"ai_reason": reason, "direction": "neutral"})
    res = br.decide(_frame(LONG_BARS), tick=0.1)
    assert res["outcome"] == "trade" and res["setup"] == "H2"


@pytest.mark.parametrize("change, expect", [
    ({"direction": "bearish"}, "回撤可能变成反转"),
    ({"ai": None}, "不在 Always In 状态"),
    ({"sig_dir": "否"}, "K1 不是合格的阳线信号棒"),
    ({"sig_long": "是"}, "信号棒过长"),
])
def test_wait_paths(judges, change, expect):
    judges.update(change)
    res = br.decide(_frame(LONG_BARS), tick=0.1)
    assert res["outcome"] == "wait" and expect in res["reason"]


def test_wait_when_triggered_on_k1_or_too_many_legs_or_no_pullback(judges):
    judges["feats"] = _feats(hl_count=HLCountState(2, 0, 1, None, "h2", "none", "K4-K1", 4, None))
    assert "已在 K1 触发" in br.decide(_frame(LONG_BARS), tick=0.1)["reason"]
    # r3.28：MAX_TRIGGERS 3→5，需 count=5（nxt=6>5）才判"趋势可能转弱"
    judges["feats"] = _feats(hl_count=HLCountState(5, 0, 2, None, "h3", "none", "K4-K1", 4, None))
    assert "趋势可能转弱" in br.decide(_frame(LONG_BARS), tick=0.1)["reason"]
    judges["feats"] = _feats(hl_count=HLCountState(0, 0, None, None, "none", "none", "K4-K1", None, None))
    assert "不追" in br.decide(_frame(LONG_BARS), tick=0.1)["reason"]
    judges["feats"] = _feats(barbwire_candidate=True)
    assert "铁丝网" in br.decide(_frame(LONG_BARS), tick=0.1)["reason"]
    judges["feats"] = _feats(spike_aftermath_hint="origin_break_risk")
    assert "反转风险" in br.decide(_frame(LONG_BARS), tick=0.1)["reason"]


def test_reject_when_no_room_to_prior_high(judges):
    bars = list(LONG_BARS)
    bars[3] = (100.8, 100.9, 100.6, 100.85)      # 前高只有 100.9：到前高 0.4R
    res = br.decide(_frame(bars), tick=0.1)
    assert res["outcome"] == "reject" and "不足 1" in res["reason"]


def test_tight_stop_uses_farther_structure_or_rejects(judges):
    # 回撤低点 100.32 贴着入场 100.5（止损 100.22 只有 0.28%），前高 102.0
    bars = [(100.36, 100.4, 100.33, 100.38), (100.4, 100.45, 100.32, 100.35),
            (100.5, 100.6, 100.34, 100.4), (100.8, 102.0, 100.6, 101.8)] + FILLER
    assert "结构止损不足" in br.decide(_frame(bars), tick=0.1)["reason"]
    judges["feats"] = _feats(supports=(99.5,))   # 更远处有支撑：用它（99.4），到前高 1.36R → 能做
    res = br.decide(_frame(bars), tick=0.1)
    assert res["plan"]["stop_loss_price"] == 99.4


def test_costs_reject_tight_one_r(judges):
    # 止损 0.31%、1R、60%：突破单成本吃掉 0.26R/0.39R → 期望为负，不做
    # 入场 100.41、止损 100.10（0.31%）、前高 100.72（正好 1R）
    bars = [(100.3, 100.4, 100.2, 100.35), (100.25, 100.3, 100.11, 100.2), (100.5, 100.6, 100.3, 100.35),
            (100.6, 100.72, 100.5, 100.7)] + FILLER
    res = br.decide(_frame(bars), tick=0.01)
    assert res["outcome"] == "reject" and "期望" in res["reason"]


def test_rr_capped_at_two(judges):
    bars = list(LONG_BARS)
    bars[3] = (100.8, 104.0, 100.6, 103.5)       # 前高 104：3.5R → 封顶 2R
    res = br.decide(_frame(bars), tick=0.1)
    assert res["plan"]["rr"] == pytest.approx(2.0) and res["plan"]["take_profit_price"] == 102.5
    assert res["plan"]["estimated_win_rate"] == 40


def test_short_mirror(judges):
    judges.update({"direction": "bearish", "ai": "AIS"})
    judges["feats"] = _feats(hl_count=HLCountState(0, 1, None, 3, "none", "l1", "K4-K1", None, 4),
                             measured_moves=(MeasuredMoveCandidate("leg_down", "x", 2.5, 97.0, "K4-K1"),))
    bars = [(100.0, 100.1, 99.6, 99.65), (99.8, 100.4, 99.7, 100.2), (99.5, 100.3, 99.4, 100.1),
            (99.2, 99.4, 98.5, 98.8)] + FILLER
    res = br.decide(_frame(bars), tick=0.1)
    p = res["plan"]
    assert res["outcome"] == "trade" and res["setup"] == "L2" and p["order_direction"] == "做空"
    assert p["entry_price"] == 99.5 and p["stop_loss_price"] == 100.5    # K1 低点 − 1 跳；反弹高点 + 1 跳
    assert p["take_profit_price"] == 98.5 and p["take_profit_price_2"] == 97.0


def _real_frame():
    """一段真实形态：先涨、再两段回撤、最后一根阳线（不打桩，跑现有程序的全部判断）。"""
    closes, px = [], 100.0
    for i in range(70):
        px += 0.25 if i % 5 else -0.3
        closes.append(px)
    for d in (-0.3, -0.25, 0.2, -0.35, -0.2, 0.45):
        px += d
        closes.append(px)
    chrono = []
    for i, c in enumerate(closes):
        o = closes[i - 1] if i else c - 0.1
        chrono.append((o, max(o, c) + 0.08, min(o, c) - 0.08, c))
    ema, emas, k = chrono[0][3], [], 2 / 21
    for _, _, _, c in chrono:
        ema = c * k + ema * (1 - k)
        emas.append(ema)
    newest_first = list(reversed(chrono))
    bars = tuple(KlineBar(seq=i + 1, ts_open=1.8e12 - i * 900000, open=o, high=h, low=l, close=c,
                          volume=1.0, closed=True) for i, (o, h, l, c) in enumerate(newest_first))
    n = len(bars)
    return KlineFrame(symbol="BTC", timeframe="15m", bars=bars,
                      indicators=IndicatorBundle(ema20=tuple(reversed(emas)), atr14=(0.4,) * n),
                      snapshot_ts_local_ms=1)


def test_engine_runs_on_real_system_functions():
    res = br.decide(_real_frame(), tick=0.01)
    assert res["outcome"] in ("trade", "wait", "reject") and res["engine"] == br.ENGINE_VERSION
    assert isinstance(res["checks"], list) and res["checks"]
    if res["outcome"] == "trade":
        p = res["plan"]
        assert p["stop_loss_price"] < p["entry_price"] < p["take_profit_price"] < p["take_profit_price_2"] \
            or p["take_profit_price_2"] < p["take_profit_price"] < p["entry_price"] < p["stop_loss_price"]


def test_macro_stock_reuses_same_daily_prices(monkeypatch):
    monkeypatch.setenv("PA_ENTRY_PROFILE", "macro_trend_3r")
    seen = []
    supplied = {}

    def closes(symbol, timeframe):
        seen.append((symbol, timeframe))
        return list(range(50, 10, -1))

    def capture(frame, tick, **kwargs):
        supplied.update(kwargs)
        return {"outcome": "wait"}

    monkeypatch.setattr(pa_rules_run.brooks_rules, "decide", capture)
    result = pa_rules_run.run(["NVDA:0.01"], "15m", fetch=lambda *_: _real_frame(),
                              trend_timeframe="1d", closes=closes)
    assert result[0]["outcome"] == "wait"
    assert seen == [("NVDA", "1d"), ("NVDA", "4h")]
    assert supplied["trend_ma"] is supplied["htf_1d_ma"] is not None


def test_runner_collects_results_and_errors():
    frame = _real_frame()

    def fetch(sym, tf):
        if sym == "BAD":
            raise RuntimeError("okx 超时")
        return frame
    out = pa_rules_run.run(["BTC:0.01", "BAD:0.1"], "15m", fetch=fetch)
    assert out[0]["symbol"] == "BTC" and out[0]["outcome"] in ("trade", "wait", "reject")
    assert out[0]["k1_close"] == frame.bars[0].close
    assert out[1]["outcome"] == "error" and "okx 超时" in out[1]["reason"]


# ── 周期影子模式 ────────────────────────────────────────────────────────────

def test_cycle_rules_shadow_logs_and_records(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", "off")      # 只记录模式下的日志措辞
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "RULES_SHADOW_LOG", tmp_path / "rules_shadow.jsonl")
    sol, soxl = cycle.POOL_BY_SYMBOL["SOL"], cycle.POOL_BY_SYMBOL["SOXL"]
    monkeypatch.setattr(cycle, "symbols_for_pa", lambda syms, limit=None: list(syms))
    monkeypatch.setattr(cycle, "rotate_crypto", lambda n=None: [sol])
    seen = []
    canned = {"SOXL": {"symbol": "SOXL", "outcome": "wait", "reason": "不在回撤中", "engine": "brooks-v2"},
              "SOL": {"symbol": "SOL", "outcome": "trade", "setup": "L2", "engine": "brooks-v2", "k1_ts": 1.0,
                      "plan": {"order_direction": "做空", "entry_price": 70.1, "stop_loss_price": 70.5,
                               "take_profit_price": 69.7, "take_profit_price_2": 69.3, "estimated_win_rate": 60,
                               "expectancy_r": 0.05, "tier": "确认"}}}

    def fake_run(cmd, timeout=300):
        seen.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        syms = [a.split(":")[0] for a in cmd if ":" in a and not a.startswith(("/", "D:", "C:"))]
        out.write_text(json.dumps([canned[x] for x in syms if x in canned]), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(cycle, "run", fake_run)
    cycle.run_rules_shadow([soxl, cycle.POOL_BY_SYMBOL["BTC"]], ["stocks", "crypto"])
    stocks_cmd, crypto_cmd, crypto15_cmd = seen
    assert crypto15_cmd[crypto15_cmd.index("--timeframe") + 1] == "15m" and "--early-timeframe" not in crypto15_cmd
    # 两套系统各用自己的参数（r2.7）：股票 15m + 日线均线；币 1H + 15m 提前单；都是均衡档
    assert stocks_cmd[-1] == "SOXL:0.01" and crypto_cmd[-1] == "SOL:0.01"
    assert stocks_cmd[stocks_cmd.index("--timeframe") + 1] == "15m" and "--trend-timeframe" in stocks_cmd
    assert crypto_cmd[crypto_cmd.index("--timeframe") + 1] == "1h"
    assert crypto_cmd[crypto_cmd.index("--early-timeframe") + 1] == "15m"
    assert stocks_cmd[stocks_cmd.index("--stance") + 1] == crypto_cmd[crypto_cmd.index("--stance") + 1] == "均衡"
    rows = [json.loads(x) for x in (tmp_path / "rules_shadow.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["outcome"] for r in rows] == ["wait", "trade", "trade"] and rows[1]["inst"] == "SOL-USDT-SWAP"
    assert [r["market"] for r in rows] == ["stocks", "crypto", "crypto"]
    assert [r["system"] for r in rows] == ["stocks", "crypto", "crypto15"]
    assert rows[2]["plan"]["tier"] == "15m"                      # 15m 独立规则的计划标成 15m
    assert rows[1]["epoch"] > 0 and rows[1]["config_version"] == cycle.CONFIG_VERSION
    text = (tmp_path / "auto_trade.log").read_text(encoding="utf-8")
    assert "影子单，只记录不下单" in text and "[规则] wait：不在回撤中" in text


def test_cycle_off_branch_runs_shadow_only_in_pa_minutes():
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    body = src[src.index("def main():"):]
    off = body.index('if SIGNAL_SOURCE == "off":')
    branch = body[off:off + 500]
    assert "run_rules_shadow(selected, modes)" in branch and "minute % 15 < 5" in branch
    assert branch.index("run_rules_shadow") < branch.index("return 0")
    assert cycle.RULES_SHADOW is True and cycle.TIMEFRAME_STOCKS == cycle.TIMEFRAME_CRYPTO


# ── 回放（分析脚本）─────────────────────────────────────────────────────────

_spec = importlib.util.spec_from_file_location("analyze_data", ROOT / "ops" / "analyze_data.py")
an = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(an)


def _b(rows):
    return [(300000 * i, *r) for i, r in enumerate(rows)]


def test_replay_stop_entry():
    plan = {"entry_price": 100.5, "stop_loss_price": 99.5, "take_profit_price": 101.5, "order_direction": "做多"}
    flat = (100.2, 100.4, 100.0, 100.2)
    win = _b([flat, (100.3, 100.6, 100.2, 100.5), (100.5, 101.6, 100.4, 101.5)] + [flat] * 100)
    assert an.replay_stop_entry(plan, 0, win, 0.0, 0.0) == {"result": "止盈", "r": 1.0}
    gap = _b([(100.7, 101.0, 100.6, 100.9), (100.9, 101.6, 100.8, 101.5)] + [flat] * 100)
    assert an.replay_stop_entry(plan, 0, gap, 0.0, 0.0)["r"] == pytest.approx(0.8)   # 跳空按开盘 100.7 成交
    assert an.replay_stop_entry(plan, 0, _b([flat] * 10), 0.0, 0.0) == {"result": "未触发"}
    lose = _b([(100.3, 100.6, 100.2, 100.5), (100.4, 100.5, 99.4, 99.6)] + [flat] * 100)
    assert an.replay_stop_entry(plan, 0, lose, 0.0008, 0.0012)["r"] == pytest.approx(-1 - 100.5 * 0.0012, abs=1e-3)


def test_rules_stats_dedupes_repeated_plans():
    plan = {"entry_price": 100.5, "stop_loss_price": 99.5, "take_profit_price": 101.5, "order_direction": "做多"}
    flat = (100.2, 100.4, 100.0, 100.2)
    bars = _b([flat, (100.3, 100.6, 100.2, 100.5), (100.5, 101.6, 100.4, 101.5)] + [flat] * 100)
    rows = [{"inst": "BTC-USDT-SWAP", "outcome": "trade", "setup": "H2", "epoch": 0.0, "plan": plan},
            {"inst": "BTC-USDT-SWAP", "outcome": "trade", "setup": "H2", "epoch": 0.0, "plan": plan},
            {"inst": "BTC-USDT-SWAP", "outcome": "wait", "reason": "不在回撤中"}]
    st = an.rules_stats(rows, {"BTC-USDT-SWAP": bars}, {"COST_WIN_PCT": 0.0005, "COST_LOSS_PCT": 0.0009})
    assert st["plans"] == 1 and st["replay"] == {"止盈": 1} and st["by_setup"]["H2"]["n"] == 1
    assert st["outcomes"] == {"trade": 2, "wait": 1}


# ── 上线路径（用户 2026-11-29 定“不做影子模式，直接上线”）────────────────────────

@pytest.fixture
def live_sandbox(monkeypatch, tmp_path):
    monkeypatch.setattr(cycle, "RULES_USE_TRIGGER_ORDERS", False)   # 这些用例测“每轮检查”模式（r2.9 前的做法）
    monkeypatch.setattr(cycle, "BASE", tmp_path)
    monkeypatch.setattr(cycle, "LOG", tmp_path / "auto_trade.log")
    monkeypatch.setattr(cycle, "RULES_PENDING_FILE", tmp_path / "rules_pending.json")
    return tmp_path


TRADE_RES = {"symbol": "SOL", "outcome": "trade", "setup": "H2",
             "plan": {"order_direction": "做多", "entry_price": 70.5, "stop_loss_price": 70.1,
                      "take_profit_price": 70.9, "take_profit_price_2": 71.3, "estimated_win_rate": 60,
                      "trade_confidence": 60}}


def test_live_mode_defaults():
    assert cycle.SIGNAL_SOURCE == "rules" and cycle.RULES_MARGIN_FACTOR == 0.5
    assert cycle.RULES_TRIGGER_MINUTES == 30 and cycle.RULES_MAX_CHASE_R == 0.3


def test_register_setups_only_trades(live_sandbox):
    pend = cycle.register_rule_setups([TRADE_RES, {"symbol": "BTC", "outcome": "wait"}], now=1000.0)
    assert list(pend) == ["SOL-USDT-SWAP"]
    st = pend["SOL-USDT-SWAP"]
    # 币的确认单（1H 信号棒）有效期两根 1H K 线（r2.7）
    assert (st["side"], st["entry"], st["stop"], st["expires"]) == ("long", 70.5, 70.1, 1000.0 + 120 * 60)
    assert (st["market"], st["tier"]) == ("crypto", "确认")
    assert json.loads((live_sandbox / "rules_pending.json").read_text(encoding="utf-8")) == pend


@pytest.mark.parametrize(("live", "accepted"), [(100.0, True), (100.2, False)])
def test_macro_profile_from_signal_to_poll_and_bridge(monkeypatch, live_sandbox, live, accepted):
    plan = dict(TRADE_RES["plan"], entry_profile="macro_trend_3r", estimated_win_rate=31,
                entry_price=100., stop_loss_price=99., take_profit_price=103., take_profit_price_2=None)
    cycle.register_rule_setups([dict(TRADE_RES, plan=plan)], now=1000.0)
    assert cycle._load_pending()["SOL-USDT-SWAP"]["entry_profile"] == plan["entry_profile"]
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda inst: live)
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    bridge_inputs = []
    def capture(sym, dec, dec_path, *args, **kwargs):
        bridge_inputs.append(json.loads(dec_path.read_text(encoding="utf-8"))["stage2_decision"])
    monkeypatch.setattr(cycle, "guards_and_execute", capture)
    cycle.process_rule_triggers(now=1060.0)
    assert bool(bridge_inputs) == accepted
    if accepted:
        assert bridge_inputs[0]["entry_profile"] == plan["entry_profile"]
        assert bridge_inputs[0]["estimated_win_rate"] == 31
    else:
        assert "扣成本期望" in (live_sandbox / "auto_trade.log").read_text(encoding="utf-8")


@pytest.mark.parametrize("live, now_off, executed, kept, why", [
    (70.40, 60, False, True, None),                  # 没触发：保留
    (70.50, 60, True, False, "突破单已触发"),          # 调用执行入口；这个桩没有向交易所发单
    (70.70, 60, False, False, "不追"),                # 超出 0.5R：不追
    (70.05, 60, False, False, "形态失效"),            # 触发前先到止损位
    (70.55, 121 * 60, False, False, "没有触发，作废"),  # 过期（币确认单 120 分钟）
    (None, 60, False, True, None),                   # 拿不到现价：下一轮再看
])
def test_process_triggers(monkeypatch, live_sandbox, live, now_off, executed, kept, why):
    cycle.register_rule_setups([TRADE_RES], now=1000.0)
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda inst: live)
    calls = []
    monkeypatch.setattr(cycle, "execute_rule_setup", lambda sym, st: calls.append((sym["symbol"], st["setup"])))
    cycle.process_rule_triggers(now=1000.0 + now_off)
    assert bool(calls) == executed
    pend = json.loads((live_sandbox / "rules_pending.json").read_text(encoding="utf-8"))
    assert ("SOL-USDT-SWAP" in pend) == kept
    if why:
        assert why in (live_sandbox / "auto_trade.log").read_text(encoding="utf-8")


def test_execute_writes_bridge_compatible_decision_and_uses_half_margin(monkeypatch, live_sandbox):
    import pa_agent_bridge_live_soxl as bridge
    st = cycle.register_rule_setups([TRADE_RES], now=1000.0)["SOL-USDT-SWAP"]
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    seen = {}

    def fake_guards(sym, dec, dec_path, long_margin, short_margin, tier, force_market=False, **kw):
        seen.update(sym=sym["symbol"], long=long_margin, short=short_margin, tier=tier, fm=force_market,
                    path=dec_path)
    monkeypatch.setattr(cycle, "guards_and_execute", fake_guards)
    assert cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], st) is True
    assert (seen["tier"], seen["fm"], seen["long"], seen["short"]) == ("币-确认", True, 50.0, 25.0)
    d = json.loads(seen["path"].read_text(encoding="utf-8"))
    ok, reason = bridge.check_decision(d, "SOL", cycle.TIER2_MIN_CONFIDENCE)
    assert ok, reason
    assert d["stage2_decision"]["stop_loss_price"] == 70.1 and d["stage2_decision"]["take_profit_price"] == 70.9
    # 1H 强逆势：不开仓
    seen.clear()
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("down", -0.02))
    assert cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], st) is False and not seen


def test_main_rules_branch_order():
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    body = src[src.index("def main():"):]
    i = body.index('if SIGNAL_SOURCE == "rules":')
    branch = body[i:body.index("return 0", i) + len("return 0")]   # 到规则分支结束（r3.0/r3.1 加了区间系统，分支变长）
    assert body.index("attach_missing_oco") < i and body.index("breaker_status") < i
    assert body.index("manage_range_orders()") < body.index("breaker_status")   # 区间收尾在熔断检查之前
    assert body.index("manage_range_orders()") < body.index("cancel_stale_orders(")   # r3.1：也在防护之前
    assert branch.index("process_rule_triggers()") < branch.index("register_rule_setups(run_rules_shadow(")
    assert branch.count("process_rule_triggers()") == 3   # r3.2：休市时段的股票顺势登记后再检查一次
    shadow_at = branch.index("register_rule_setups(run_rules_shadow(")
    closed_at = branch.index("register_rule_setups(run_closed_stock_trend())")
    assert shadow_at < closed_at < branch.index('run_range_rules("stocks"') < branch.index('run_range_rules("crypto"')
    assert "range_entries_allowed()" in branch[shadow_at:closed_at]   # 只在正股休市、离开始交易 1 小时以上时跑


# ── r2.6.1 审查修正 ─────────────────────────────────────────────────────────

def test_trigger_rechecks_rr_and_expectancy_at_fill(monkeypatch, live_sandbox):
    # 计划 1R（入场 70.5、止损 70.1、TP1 70.9）：现价 70.55 时只剩 0.35/0.45 ≈ 0.78R → 不追
    cycle.register_rule_setups([TRADE_RES], now=1000.0)
    monkeypatch.setattr(cycle.trade_guard, "live_price", lambda inst: 70.55)
    calls = []
    monkeypatch.setattr(cycle, "execute_rule_setup", lambda sym, st: calls.append(sym["symbol"]))
    cycle.process_rule_triggers(now=1060.0)
    assert not calls
    assert "重算盈亏比 0.78 不足 1" in (live_sandbox / "auto_trade.log").read_text(encoding="utf-8")
    # 计划 2R（TP1 71.3）：现价 70.55 时 0.75/0.45 ≈ 1.67R，期望为正 → 执行
    res = json.loads(json.dumps(TRADE_RES))
    res["plan"]["take_profit_price"] = 71.3
    cycle.register_rule_setups([res], now=1000.0)
    cycle.process_rule_triggers(now=1060.0)
    assert calls == ["SOL"]


def test_new_round_non_trade_cancels_pending(live_sandbox):
    cycle.register_rule_setups([TRADE_RES], now=1000.0)
    pend = cycle.register_rule_setups([{"symbol": "SOL", "outcome": "wait", "reason": "K1 不是合格的阳线信号棒"},
                                       {"symbol": "BTC", "outcome": "wait", "reason": "不在回撤中"}], now=1900.0)
    assert pend == {}
    assert "撤销未触发的突破单" in (live_sandbox / "auto_trade.log").read_text(encoding="utf-8")


def test_engine_plan_carries_stop_entry_costs(judges):
    p = br.decide(_frame(LONG_BARS), tick=0.1)["plan"]
    assert p["cost_win_pct"] == pytest.approx(tm.COST_WIN_PCT + br.STOP_ENTRY_EXTRA_COST)
    assert p["cost_loss_pct"] == pytest.approx(tm.COST_LOSS_PCT + br.STOP_ENTRY_EXTRA_COST)
    assert br.expectancy_r(0.6, 1.0, 0.01, 0.0008, 0.0012) == pytest.approx(br.equation(0.6, 1.0, 0.01))


# ── r2.7：档位、提前单、两套系统、股票收盘前平仓 ──────────────────────────────────

def test_ma_state():
    up = [100 + 0.1 * (30 - i) for i in range(30)]          # 新到旧：越新越高
    m = br.ma_state(up)
    assert m["above"] and m["align_bull"] and not m["align_bear"]
    assert br.ma_state(up[:10]) is None


def test_balanced_requires_520_state(judges):
    # 均衡：不传 trend_ma 时用主周期自己的收盘价；MA5 在 MA20 上方 → 照常
    assert br.decide(_frame(LONG_BARS), tick=0.1, stance="均衡")["outcome"] == "trade"
    down = {"ma5": 99.0, "ma10": 99.5, "ma20": 100.0, "ma20_prev3": 100.1, "above": False, "below": True,
            "align_bull": False, "align_bear": True}
    res = br.decide(_frame(LONG_BARS), tick=0.1, stance="均衡", trend_ma=down)
    # r4.0：试仓档默认关闭——只差 520 这一条时观望，不再试仓
    assert res["outcome"] == "wait" and "520 状态不符" in res["reason"]
    # 试仓机制本身仍在：显式打开时，只差 520 按试仓做（八分之一仓）；信号棒缩量时不试仓
    br.TRIAL_ENABLED = True
    try:
        res = br.decide(_frame(LONG_BARS), tick=0.1, stance="均衡", trend_ma=down)
        assert res["outcome"] == "trade" and res["plan"]["tier"] == "试仓" and "520" in res["plan"]["trial_reasons"][0]
        assert "试仓" in res["reason"]
        weak = _frame(LONG_BARS)                                                     # 信号棒缩量：不试仓
        k1 = weak.bars[0]
        weak = KlineFrame(symbol=weak.symbol, timeframe=weak.timeframe, indicators=weak.indicators, snapshot_ts_local_ms=1,
                          bars=(KlineBar(seq=1, ts_open=k1.ts_open, open=k1.open, high=k1.high, low=k1.low, close=k1.close,
                                         volume=0.5, closed=True),) + tuple(weak.bars[1:]))
        res = br.decide(weak, tick=0.1, stance="均衡", trend_ma=down)
        assert res["outcome"] == "wait" and "试仓要信号棒的成交量" in res["reason"]
    finally:
        br.TRIAL_ENABLED = False
    res = br.decide(_frame(LONG_BARS), tick=0.1, stance="保守", trend_ma=down)
    assert res["outcome"] == "wait" and "520 状态不符" in res["reason"]           # 保守档不试仓


BULL_MA = {"ma5": 101.0, "ma10": 100.6, "ma20": 100.2, "ma20_prev3": 100.0, "above": True, "below": False,
           "align_bull": True, "align_bear": False}


def test_conservative_tier(judges):
    # 保守：多头排列 + Always In 强 + 回踩 20 线 + 盈亏比 ≥ 1.5；到前高只有 1R → 不做
    res = br.decide(_frame(LONG_BARS), tick=0.1, stance="保守", trend_ma=BULL_MA)
    assert res["outcome"] == "reject" and "不足 1.5" in res["reason"]
    bars = list(LONG_BARS)
    bars[3] = (100.8, 102.0, 100.6, 101.8)          # 前高 102：1.5R
    res = br.decide(_frame(bars), tick=0.1, stance="保守", trend_ma=BULL_MA)
    assert res["outcome"] == "trade" and res["plan"]["rr"] == pytest.approx(1.5)
    assert "不是多头排列" in br.decide(_frame(bars), tick=0.1, stance="保守",
                                    trend_ma=dict(BULL_MA, align_bull=False))["reason"]
    judges["ai_reason"] = "（结构弱/回撤深，弱AIL）"
    assert "Always In 不够强" in br.decide(_frame(bars), tick=0.1, stance="保守", trend_ma=BULL_MA)["reason"]


def test_conservative_needs_pullback_to_ema(judges):
    bars = list(LONG_BARS)
    bars[3] = (100.8, 102.0, 100.6, 101.8)
    far = _frame(bars, ema=98.0)                    # 20 线在 98，回撤最低 99.6 没回到附近
    assert "没有回到 20 线附近" in br.decide(far, tick=0.1, stance="保守", trend_ma=BULL_MA)["reason"]


def test_h1_by_tier(judges):
    judges["feats"] = _feats(hl_count=HLCountState(0, 0, None, None, "none", "none", "K4-K1", 4, None))
    judges.update({"mom": "是", "ai_reason": "（结构弱/回撤深，弱AIL）"})
    assert br.decide(_frame(LONG_BARS), tick=0.1, stance="激进")["outcome"] == "wait"       # 激进：H1 要强 AI
    assert br.decide(_frame(LONG_BARS), tick=0.1, stance="极度激进")["setup"] == "H1"       # 极度激进：惯性强即可
    judges["ai_reason"] = "（结构确认，强AIL）"     # 保守档先要求 Always In 强，再看 H1
    assert "保守档不做 H1" in br.decide(_frame(LONG_BARS), tick=0.1, stance="保守", trend_ma=BULL_MA)["reason"]


def _tf(frame, tf):
    return KlineFrame(symbol=frame.symbol, timeframe=tf, bars=frame.bars, indicators=frame.indicators,
                      snapshot_ts_local_ms=1)


def test_early_entry_on_15m_signal(judges):
    main = _tf(_frame(LONG_BARS), "1h")
    early = _tf(_frame([(100.0, 100.2, 99.9, 100.15)] + FILLER), "15m")
    judges["sig_by_tf"] = {"1h": "否", "15m": "是"}  # 1H 信号棒不合格，15m 合格
    res = br.decide(main, tick=0.1, early_frame=early)
    assert res["outcome"] == "trade" and res["plan"]["tier"] == "提前" and res["plan"]["signal_tf"] == "15m"
    assert res["plan"]["entry_price"] == 100.3      # 15m K1 高点 + 1 跳；止损、目标仍按 1H 结构
    assert res["plan"]["stop_loss_price"] == 99.5 and res["plan"]["take_profit_price"] == 101.5
    judges["sig_by_tf"] = {"1h": "否", "15m": "否"}
    assert "15m 也没有合格信号棒" in br.decide(main, tick=0.1, early_frame=early)["reason"]
    judges["sig_by_tf"] = {"1h": "是", "15m": "是"}  # 1H 合格时就是确认单
    assert br.decide(main, tick=0.1, early_frame=early)["plan"]["tier"] == "确认"
    judges["sig_by_tf"] = {"1h": "否", "15m": "是"}  # 保守档不做提前单
    assert br.decide(main, tick=0.1, early_frame=early, stance="保守", trend_ma=BULL_MA)["outcome"] == "wait"


def test_runner_passes_early_frame_and_daily_ma(monkeypatch):
    seen = {}

    def fake_decide(frame, tick, early_frame=None, stance="激进", trend_ma=None):
        seen.update(tf=frame.timeframe, early=getattr(early_frame, "timeframe", None), stance=stance, ma=trend_ma)
        return {"engine": "x", "outcome": "wait", "reason": "r", "checks": [], "setup": None, "plan": None}
    monkeypatch.setattr(br, "decide", fake_decide)
    frames = {"1h": _tf(_real_frame(), "1h"), "15m": _tf(_real_frame(), "15m")}
    pa_rules_run.run(["SOXL:0.01"], "15m", fetch=lambda s, tf: frames[tf], stance="均衡",
                     trend_timeframe="1d", closes=lambda s, tf: [100 + i * 0.1 for i in range(30)])
    assert seen["tf"] == "15m" and seen["early"] is None and seen["stance"] == "均衡" and seen["ma"]["below"]
    pa_rules_run.run(["BTC:0.1"], "1h", fetch=lambda s, tf: frames[tf], early_timeframe="15m", stance="均衡")
    assert (seen["tf"], seen["early"], seen["ma"]) == ("1h", "15m", None)


def U(y, mo, d, h, mi=0):
    from datetime import datetime, timezone
    return datetime(y, mo, d, h, mi, tzinfo=timezone.utc)


def test_register_expiry_by_market_and_tier(live_sandbox):
    t = U(2026, 11, 30, 15, 0).timestamp()          # 美东周一 10:00，股票可开仓
    early = json.loads(json.dumps(TRADE_RES))
    early["plan"]["tier"] = "提前"
    stock = {"symbol": "SOXL", "outcome": "trade", "setup": "H2",
             "plan": dict(TRADE_RES["plan"], entry_price=30.5, stop_loss_price=30.1, take_profit_price=30.9)}
    pend = cycle.register_rule_setups([early, stock], now=t)
    assert pend["SOL-USDT-SWAP"]["expires"] == round(t + 30 * 60, 1) and pend["SOL-USDT-SWAP"]["tier"] == "提前"
    assert pend["SOXL-USDT-SWAP"]["expires"] == round(t + 30 * 60, 1)
    assert pend["SOXL-USDT-SWAP"]["market"] == "stocks"
    # 下一轮给出同一个计划：沿用原来的有效期，不重新计时
    pend2 = cycle.register_rule_setups([early], now=t + 900)
    assert pend2["SOL-USDT-SWAP"]["expires"] == round(t + 30 * 60, 1)


def test_stock_entries_close_one_hour_before_close(live_sandbox):
    stock = {"symbol": "SOXL", "outcome": "trade", "setup": "H2",
             "plan": dict(TRADE_RES["plan"], entry_price=30.5, stop_loss_price=30.1, take_profit_price=30.9)}
    late = U(2026, 11, 30, 20, 5).timestamp()       # 美东 15:05
    assert cycle.register_rule_setups([stock], now=late) == {}
    assert cycle.stock_entries_closed(U(2026, 11, 27, 17, 30))      # 感恩节次日提前收盘：12:30 起不开新仓
    assert not cycle.stock_entries_closed(U(2026, 11, 27, 16, 30))  # 11:30 可以


def test_execute_early_and_stock_tier_labels(monkeypatch, live_sandbox):
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    seen = []

    def fake_guards(sym, dec, path, lm, sm, tier, force_market=False, **k):
        seen.append((tier, lm, sm))
    monkeypatch.setattr(cycle, "guards_and_execute", fake_guards)
    cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], {"side": "long", "entry": 70.5, "stop": 70.1,
                                                           "tp1": 70.9, "tp2": 71.3, "tier": "提前",
                                                           "market": "crypto"})
    cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOXL"], {"side": "long", "entry": 30.5, "stop": 30.1,
                                                            "tp1": 30.9, "tp2": 31.3, "tier": "确认",
                                                            "market": "stocks"})
    assert seen == [("币-提前", 25.0, 12.5), ("股-确认", 50.0, 25.0)]


def test_flat_stocks_before_close(monkeypatch, live_sandbox):
    today_open = U(2026, 11, 30, 14, 30).timestamp() * 1000      # 美东 09:30
    monkeypatch.setattr(cycle, "positions", lambda inst: [
        {"posSide": "long", "pos": 2.0, "margin": 10, "cTime": today_open + 3600e3},   # 今天开的
        {"posSide": "short", "pos": 1.0, "margin": 5, "cTime": today_open - 86400e3},  # 昨天留下的
    ] if inst == "SOXL-USDT-SWAP" else [])
    closed = []
    monkeypatch.setattr(cycle.trade_guard, "close_position_market",
                        lambda inst, side, log: closed.append((inst, side)))
    monkeypatch.setattr(cycle.trade_guard, "position_owner", lambda inst, q: "system")   # r3.0：只平系统开的
    cycle._save_pending({"SOXL-USDT-SWAP": {"symbol": "SOXL"}, "SOL-USDT-SWAP": {"symbol": "SOL"}})
    cycle.flat_stocks_before_close(U(2026, 11, 30, 19, 0))       # 美东 14:00：不动
    assert closed == []
    cycle.flat_stocks_before_close(U(2026, 11, 30, 20, 50))      # 美东 15:50：只平今天开的
    assert closed == [("SOXL-USDT-SWAP", "long")]
    assert list(cycle._load_pending()) == ["SOL-USDT-SWAP"]       # 股票的待触发单撤掉，币的不动
    closed.clear()
    cycle.flat_stocks_before_close(U(2026, 11, 30, 21, 40))      # 收盘后 40 分钟：不再重试
    assert closed == []
    cycle.flat_stocks_before_close(U(2026, 11, 28, 20, 50))      # 周六：不是交易日
    assert closed == []


# ── r2.8：币另跑 15m 独立规则（用户：“符合条件的 15 分钟也可以下单”）────────────────

def _res(system, outcome="trade", entry=70.5, tier=None):
    r = {"symbol": "SOL", "outcome": outcome, "setup": "H2", "system": system, "reason": "x"}
    if outcome == "trade":
        r["plan"] = dict(TRADE_RES["plan"], entry_price=entry, tier=tier or ("15m" if system == "crypto15" else "确认"))
    return r


def test_crypto15_registration_prefers_1h(live_sandbox):
    t = 1000.0
    p = cycle.register_rule_setups([_res("crypto")], now=t)
    assert p["SOL-USDT-SWAP"]["system"] == "crypto"
    p = cycle.register_rule_setups([_res("crypto15", entry=70.6)], now=t + 60)      # 已有 1H 的单：15m 不登记
    assert p["SOL-USDT-SWAP"]["system"] == "crypto" and p["SOL-USDT-SWAP"]["entry"] == 70.5
    p = cycle.register_rule_setups([_res("crypto15", outcome="wait")], now=t + 120)  # 15m 的观望不撤 1H 的单
    assert "SOL-USDT-SWAP" in p
    p = cycle.register_rule_setups([_res("crypto", outcome="wait")], now=t + 180)    # 1H 自己观望：撤
    assert p == {}
    p = cycle.register_rule_setups([_res("crypto15", entry=70.6)], now=t + 240)      # 没有 1H 单：15m 登记
    st = p["SOL-USDT-SWAP"]
    assert (st["system"], st["tier"], st["expires"]) == ("crypto15", "15m", round(t + 240 + 30 * 60, 1))
    p = cycle.register_rule_setups([_res("crypto")], now=t + 300)                    # 1H 出单：替换 15m 的单
    assert p["SOL-USDT-SWAP"]["system"] == "crypto" and p["SOL-USDT-SWAP"]["entry"] == 70.5


def test_execute_15m_tier_label_and_margin(monkeypatch, live_sandbox):
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("down", -0.01))   # 做空：顺 1H 下跌趋势
    seen = []

    def fake_guards(sym, dec, path, lm, sm, tier, force_market=False, **k):
        seen.append((tier, lm, sm))
    monkeypatch.setattr(cycle, "guards_and_execute", fake_guards)
    cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], {"side": "short", "entry": 70.5, "stop": 70.9,
                                                           "tp1": 70.1, "tp2": 69.7, "tier": "15m",
                                                           "market": "crypto", "system": "crypto15"})
    assert seen == [("币-15m", 25.0, 12.5)]
