"""2026-11-29 r2.6：Brooks 规则引擎（brooks_rules）、运行入口、周期影子模式、导出与回放。"""
from __future__ import annotations

import importlib.util
import json
import math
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
    monkeypatch.setattr(dn, "judge_always_in", lambda f: NodeFill("2.4", "是" if state["ai"] else "否",
                                                                  state["ai_reason"], "K8-K1", branch=state["ai"]))
    monkeypatch.setattr(dn, "judge_momentum_strength", lambda f, direction="neutral": NodeFill(
        "2.5", state["mom"], "x", "K8-K1"))
    monkeypatch.setattr(dn, "judge_signal_bar_direction", lambda s, d, g: NodeFill("9.2", state["sig_dir"], "x", "K1"))
    monkeypatch.setattr(dn, "judge_signal_bar_length", lambda s, g: NodeFill("9.3", state["sig_long"], "x", "K1"))
    monkeypatch.setattr(mf, "compute_simple_market_features", lambda f, **k: state["feats"])
    monkeypatch.setattr(kf, "compute_kline_geometry_features", lambda f, **k: [SimpleNamespace(seq=1)])
    return state


def test_constants_match_system():
    assert br.MIN_STOP_PCT == tm.MIN_STOP_DISTANCE_PCT == cycle.MIN_RISK_PCT
    assert br.MAX_RR == tm.MAX_TP1_RISK_REWARD_RATIO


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
    judges["feats"] = _feats(hl_count=HLCountState(3, 0, 2, None, "h3", "none", "K4-K1", 4, None))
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
    seen = {}

    def fake_run(cmd, timeout=300):
        seen["cmd"] = cmd
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([
            {"symbol": "SOXL", "outcome": "wait", "reason": "不在回撤中", "engine": "brooks-v1"},
            {"symbol": "SOL", "outcome": "trade", "setup": "L2", "engine": "brooks-v1", "k1_ts": 1.0,
             "plan": {"order_direction": "做空", "entry_price": 70.1, "stop_loss_price": 70.5,
                      "take_profit_price": 69.7, "take_profit_price_2": 69.3, "estimated_win_rate": 60,
                      "expectancy_r": 0.05}}]), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(cycle, "run", fake_run)
    cycle.run_rules_shadow([soxl, cycle.POOL_BY_SYMBOL["BTC"]], ["stocks", "crypto"])
    assert seen["cmd"][-2:] == ["SOXL:0.01", "SOL:0.01"]
    rows = [json.loads(x) for x in (tmp_path / "rules_shadow.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["outcome"] for r in rows] == ["wait", "trade"] and rows[1]["inst"] == "SOL-USDT-SWAP"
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
    assert (st["side"], st["entry"], st["stop"], st["expires"]) == ("long", 70.5, 70.1, 1000.0 + 30 * 60)
    assert json.loads((live_sandbox / "rules_pending.json").read_text(encoding="utf-8")) == pend


@pytest.mark.parametrize("live, now_off, executed, kept, why", [
    (70.40, 60, False, True, None),                  # 没触发：保留
    (70.50, 60, True, False, "已执行"),               # 正好在入场价触发：盈亏比仍是 1，期望为正，执行
    (70.70, 60, False, False, "不追"),                # 超出 0.5R：不追
    (70.05, 60, False, False, "形态失效"),            # 触发前先到止损位
    (70.55, 31 * 60, False, False, "没有触发，作废"),  # 过期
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
    assert (seen["tier"], seen["fm"], seen["long"], seen["short"]) == ("规则", True, 50.0, 25.0)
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
    branch = body[i:i + 700]
    assert body.index("attach_missing_oco") < i and body.index("breaker_tripped") < i
    assert branch.index("process_rule_triggers()") < branch.index("register_rule_setups(run_rules_shadow(")
    assert branch.count("process_rule_triggers()") == 2 and "return 0" in branch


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
