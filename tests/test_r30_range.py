"""2026-11-30 r3.0：股票合约区间系统（正股不交易的时段，两头挂只做挂单的限价单、往复）。
规则引擎 decide_range、时段、桥接区间单、护栏、挂单登记与每轮管理、收尾、熔断撤单、分析脚本。所有 OKX 调用都打桩。"""
from __future__ import annotations

import importlib.util
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import auto_trade_cycle as cycle
import brooks_rules as br
import pa_agent_bridge_live_soxl as bridge
import pa_rules_run
from pa_agent.ai import decision_nodes as dn
from pa_agent.ai import market_features as mf
from pa_agent.ai.decision_nodes import NodeFill, PreflightResult
from pa_agent.data.base import IndicatorBundle, KlineBar, KlineFrame

ROOT = Path(__file__).resolve().parents[1]
INST = "SOXL-USDT-SWAP"

# ── 规则引擎 ────────────────────────────────────────────────────────────────────

# 旧到新：99.0–101.0 的区间（上沿碰 4 次、下沿碰 3 次），K1 收在 100.0
RANGE_BARS = [
    (100.0, 100.2, 99.8, 100.0), (100.0, 100.6, 99.9, 100.5), (100.5, 101.0, 100.3, 100.8),
    (100.8, 100.9, 100.0, 100.1), (100.1, 100.2, 99.4, 99.6), (99.6, 99.7, 99.0, 99.2),
    (99.2, 99.9, 99.1, 99.8), (99.8, 100.5, 99.7, 100.4), (100.4, 100.9, 100.3, 100.7),
    (100.7, 100.8, 100.0, 100.1), (100.1, 100.2, 99.5, 99.6), (99.6, 99.7, 99.1, 99.3),
    (99.3, 99.9, 99.2, 99.8), (99.8, 100.4, 99.7, 100.3), (100.3, 100.95, 100.2, 100.6),
    (100.6, 100.7, 99.9, 100.0), (100.0, 100.1, 99.4, 99.5), (99.5, 99.6, 99.05, 99.4),
    (99.4, 99.9, 99.3, 99.8), (99.8, 100.3, 99.7, 100.2), (100.2, 100.5, 100.0, 100.1),
    (100.1, 100.3, 99.8, 99.9), (99.9, 100.2, 99.8, 100.1), (100.1, 100.25, 99.9, 100.0),
]
FILLER = [(100.0, 100.2, 99.8, 100.0)] * 8


def _rows(last=None, blocks=4, shift=0.0, squeeze=1.0):
    """区间看最近 100 根（用户 2026-11-30 定）：把 24 根的区间重复 4 次，横盘走满整个窗口；last 换掉 K1。"""
    rows = [tuple(100 + shift + (x - 100) * squeeze for x in b) for b in RANGE_BARS] * blocks
    return rows[:-1] + [last] if last else rows


def _frame(oldest_first, atr=0.5, scale=1.0):
    rows = [tuple(100 + (x - 100) * scale for x in b) for b in FILLER + list(oldest_first)]
    newest = list(reversed(rows))
    bars = tuple(KlineBar(seq=i + 1, ts_open=1.8e12 - i * 300000, open=o, high=h, low=lo, close=c,
                          volume=1.0, closed=True) for i, (o, h, lo, c) in enumerate(newest))
    n = len(bars)
    return KlineFrame(symbol="SOXL", timeframe="5m", bars=bars,
                      indicators=IndicatorBundle(ema20=(100.0,) * n, atr14=(atr * scale,) * n),
                      snapshot_ts_local_ms=1)


@pytest.fixture
def pa(monkeypatch):
    """PA_Agent 的判断换成可控的假结果，只测区间引擎自己的逻辑。"""
    monkeypatch.setenv("PA_EQUATION_INCLUDE_COSTS", "1")
    state = {"ai": None, "ai_reason": "", "barbwire": False, "dir": "neutral", "mom": "否", "vb": 1.0}
    monkeypatch.setattr(dn, "judge_direction", lambda f: (state["dir"], NodeFill("2.3", "是", "x", "K8-K1")))
    # r3.2 选边用的阳线量 / 阴线量：默认两边一样（不偏），测试里按需要改
    monkeypatch.setattr(br, "volume_balance", lambda bars, n=20: {"up": 1.0, "down": 1.0, "ratio": state["vb"]})
    monkeypatch.setattr(dn, "judge_momentum_strength", lambda f, direction="neutral": NodeFill(
        "2.5", state["mom"], "x", "K8-K1"))
    monkeypatch.setattr(dn, "check_preflight_data", lambda f: PreflightResult(True, "ok", None))
    monkeypatch.setattr(dn, "judge_always_in", lambda f: NodeFill("2.4", "是" if state["ai"] else "否",
                                                                  state["ai_reason"], "K8-K1", branch=state["ai"]))
    monkeypatch.setattr(mf, "compute_simple_market_features",
                        lambda f, **k: SimpleNamespace(barbwire_candidate=state["barbwire"], barbwire_score=0.9))
    return state


def test_clean_range_gives_both_sides(pa):
    # r3.14 两头都挂 + r3.20：只有干净无方向偏向（score=0，近端方向中性 + 成交量均衡）的宽区间才两头都挂
    pa["dir"] = "neutral"
    res = br.decide_range(_frame(_rows()), 0.01)
    assert res["outcome"] == "trade" and res["kind"] == "range" and res["plan"] is None
    assert (res["range"]["high"], res["range"]["low"]) == (101.0, 99.0)
    assert res["range"]["touches_high"] >= 2 and res["range"]["touches_low"] >= 2
    assert all(res["range"]["spread"].values())                     # 前后半段上下沿都碰过
    assert list(res["plans"]) == ["long", "short"]                  # r3.14：两头都挂
    # r3.23 真·两档：每边内档(15%) + 边缘档(8%)；desc 两档价都列（内档在前）
    assert "多单挂 99.3/99.16" in res["reason"] and "空单挂 100.7/100.84" in res["reason"]
    assert res["range"]["side_pick"]["pick"] == "both" and res["range"]["side_pick"]["score"] == 0   # r3.20：中性才两头挂
    lg, sh = res["plans"]["long"], res["plans"]["short"]            # 每边是 [内档, 边缘档] 两档 list
    assert [p["range_tier"] for p in lg] == ["inner", "edge"] and [p["range_tier"] for p in sh] == ["inner", "edge"]
    lg_in, lg_ed = lg
    sh_in, sh_ed = sh
    # 边缘档 = r3.19 的老单档（8% 入场、边缘外 20% 止损；TP 三段：TP1 中线、TP2 对面挂单价 3/4、TP3 对面挂单价）
    assert (lg_ed["entry_price"], lg_ed["stop_loss_price"], lg_ed["take_profit_price"],
            lg_ed["take_profit_price_2"], lg_ed["take_profit_price_3"]) == (99.16, 98.6, 100.0, 100.42, 100.84)
    assert (sh_ed["entry_price"], sh_ed["stop_loss_price"], sh_ed["take_profit_price"],
            sh_ed["take_profit_price_2"], sh_ed["take_profit_price_3"]) == (100.84, 101.4, 100.0, 99.58, 99.16)
    # 内档 = r3.19 前的 15% 入场（找回参与度）、同一结构止损、TP1 也在中线、对面用内档价（R:R≈1.0）
    assert (lg_in["entry_price"], lg_in["stop_loss_price"], lg_in["take_profit_price"],
            lg_in["take_profit_price_2"], lg_in["take_profit_price_3"]) == (99.3, 98.6, 100.0, 100.35, 100.7)
    assert (sh_in["entry_price"], sh_in["stop_loss_price"], sh_in["take_profit_price"],
            sh_in["take_profit_price_2"], sh_in["take_profit_price_3"]) == (100.7, 101.4, 100.0, 99.65, 99.3)
    # 边缘档 8% 入场离止损只 0.56（< 1 个 ATR 0.5 的放置间隔）：中间段放不下，只剩结构止损一段
    assert lg_ed["stop_stages"] == [] and sh_ed["stop_stages"] == []
    assert lg_ed["order_type"] == "区间单" and lg_ed["tier"] == "区间" and lg_ed["signal_tf"] == "5m"
    assert lg_ed["estimated_win_rate"] == 50 and lg_ed["expectancy_r"] > 0   # 边缘档 RR=1.5 → 胜率档 50%、期望为正
    assert lg_in["estimated_win_rate"] >= 50 and lg_in["expectancy_r"] > 0   # 内档 RR≈1.0 → 胜率档更高、期望仍为正
    assert lg_ed["cost_win_pct"] == pytest.approx(0.0005) and lg_ed["cost_loss_pct"] == pytest.approx(0.0009)  # 挂单入场


def test_weak_always_in_is_still_a_range_but_strong_is_not(pa):
    pa["ai"], pa["ai_reason"] = "AIL", "判定为AIL（近端）"
    assert br.decide_range(_frame(_rows()), 0.01)["outcome"] == "trade"
    pa["ai_reason"] = "判定为AIL（结构确认，强AIL）"
    res = br.decide_range(_frame(_rows()), 0.01)
    assert res["outcome"] == "wait" and "强 AIL" in res["reason"]


def test_barbwire_and_narrow_and_untested_ranges_wait(pa):
    pa["barbwire"] = True
    assert "铁丝网" in br.decide_range(_frame(_rows()), 0.01)["reason"]
    pa["barbwire"] = False
    res = br.decide_range(_frame(_rows(), atr=1.5), 0.01)          # 高度 2.0 只有 1.3 个 ATR
    assert res["outcome"] == "wait" and "太窄" in res["reason"]
    stair = [(99.0 + i * 0.02 + 0.2, 99.0 + i * 0.02 + 0.4, 99.0 + i * 0.02, 99.0 + i * 0.02 + 0.2)
             for i in range(100)]                                        # 一路走高：没有来回碰边
    res = br.decide_range(_frame(stair), 0.01)
    assert res["outcome"] == "wait" and "还没走出来" in res["reason"]


def test_k1_closing_outside_waits(pa):
    res = br.decide_range(_frame(_rows(last=(100.8, 101.4, 100.7, 101.3))), 0.01)
    assert res["outcome"] == "wait" and "区间之外" in res["reason"]


def test_price_past_one_entry_keeps_only_the_other_side(pa):
    res = br.decide_range(_frame(_rows(last=(99.3, 99.4, 99.08, 99.12))), 0.01)   # 现价 99.12 已在多单挂单价 99.16（8%）下方
    assert res["outcome"] == "trade" and list(res["plans"]) == ["short"]
    assert "本轮不挂多单" in res["reason"]


@pytest.mark.parametrize("scale, word", [(0.25, "止损"), (0.45, "止损")])   # r3.19：8% 缩进后 RR 升到 1.5，0.45 小区间按「止损不足 0.3%」拦（原 15% 下走「期望为负」那档，8% 下不再触发）
def test_range_too_small_for_costs_rejects(pa, scale, word):
    res = br.decide_range(_frame(_rows(), scale=scale), 0.01)
    assert res["outcome"] == "reject" and word in res["reason"] and not res["plans"]


def test_strong_push_pulls_the_order_on_that_edge(pa):
    pa["dir"], pa["mom"] = "bullish", "是"                    # 朝上沿冲得猛：上沿先不挂空
    res = br.decide_range(_frame(_rows()), 0.01)
    assert res["outcome"] == "trade" and list(res["plans"]) == ["long"] and "强推不去接" in res["reason"]
    pa["dir"] = "bearish"                                         # 朝下沿冲得猛：下沿先不挂多
    assert list(br.decide_range(_frame(_rows()), 0.01)["plans"]) == ["short"]
    pa["dir"], pa["mom"] = "neutral", "否"                        # 惯性不强 + 无方向偏向：r3.14/r3.20 两头都挂
    res = br.decide_range(_frame(_rows()), 0.01)
    assert list(res["plans"]) == ["long", "short"] and "强推不去接" not in res["reason"]


def test_trend_inside_the_window_is_not_a_range(pa):
    # 前半段在 99–100 来回、后半段在 100–101 来回：下沿只在前半段、上沿只在后半段——是趋势里的一段，不该当区间
    rows = _rows(blocks=2, shift=-0.5, squeeze=0.5) + _rows(blocks=2, shift=0.5, squeeze=0.5)
    res = br.decide_range(_frame(rows), 0.01)
    # 真实意图：不接成区间（wait）。r3.27 窗口 100→60 后，这段改由"碰沿次数不够"先挡（而非"没横盘走满"）——
    # 两道闸都正确地拒掉趋势段，故不钉死具体原因，只校验没产出可做区间。
    assert res["outcome"] == "wait" and not res.get("plans")
    assert ("没有横盘走满" in res["reason"]) or ("还没走出来" in res["reason"])


def test_not_enough_bars_waits(pa):
    # r3.27：RANGE_LOOKBACK 100→60，需 >=61 根才判区间；给 60 根（< LOOKBACK+1）触发"K 线不足"的 wait
    short = KlineFrame(symbol="SOXL", timeframe="5m", bars=_frame(_rows()).bars[:60],
                       indicators=IndicatorBundle(ema20=(100.0,) * 60, atr14=(0.5,) * 60), snapshot_ts_local_ms=1)
    assert br.RANGE_LOOKBACK == 60
    assert br.decide_range(short, 0.01)["outcome"] == "wait"


def test_run_range_uses_decide_range(monkeypatch):
    frame = _frame(RANGE_BARS)
    monkeypatch.setattr(br, "decide_range", lambda f, tick=None: {"outcome": "trade", "kind": "range",
                                                                  "plans": {"long": {"entry_price": 1}}})
    out = pa_rules_run.run_range(["SOXL:0.01"], fetch=lambda sym, tf: frame, range_mode="fixed60")
    assert out[0]["symbol"] == "SOXL" and out[0]["timeframe"] == "5m" and out[0]["k1_close"] == frame.bars[0].close

    def boom(sym, tf):
        raise RuntimeError("网络断了")
    bad = pa_rules_run.run_range(["SOXL:0.01"], fetch=boom, range_mode="fixed60")
    assert bad[0]["outcome"] == "error" and bad[0]["plans"] == {} and "网络断了" in bad[0]["reason"]


# ── 时段 ──────────────────────────────────────────────────────────────────────

def _utc(*a):
    return datetime(*a, tzinfo=timezone.utc)


@pytest.mark.parametrize("now, inside, mins", [
    (_utc(2026, 12, 1, 2, 0), True, 420.0),       # 周一 21:00 ET（盘后结束后）→ 周二 04:00 ET
    (_utc(2026, 12, 1, 12, 0), False, 0.0),       # 周二 07:00 ET：盘前，正股在交易
    (_utc(2026, 12, 1, 20, 0), False, 0.0),       # 周二 15:00 ET：正式时段
    (_utc(2026, 11, 28, 15, 0), True, 2520.0),    # 周六 → 周一 04:00 ET
    (_utc(2026, 11, 26, 15, 0), True, 1080.0),    # 感恩节休市全天 → 周五 04:00 ET
    (_utc(2026, 11, 27, 21, 30), False, 0.0),     # 提前收盘日 16:30 ET：盘后还在（到 17:00）
    (_utc(2026, 11, 27, 22, 30), True, 3510.0),   # 提前收盘日 17:30 ET 起 → 周一 04:00 ET
    (_utc(2027, 3, 13, 12, 0), True, 2640.0),     # 周六 → 周一 04:00 EDT（夏令时，08:00 UTC）
])
def test_range_window(now, inside, mins):
    assert cycle.range_window(now) == (inside, pytest.approx(mins))


def test_entries_stop_an_hour_before_and_flatten_15_minutes_before():
    assert cycle.range_entries_allowed(_utc(2026, 11, 30, 7, 59))        # 周一 02:59 ET：还有 61 分钟
    assert not cycle.range_entries_allowed(_utc(2026, 11, 30, 8, 0))     # 正好 60 分钟：不挂新单
    assert not cycle.range_flatten_due(_utc(2026, 11, 30, 8, 44))
    assert cycle.range_flatten_due(_utc(2026, 11, 30, 8, 45))            # 15 分钟：平仓
    assert cycle.range_flatten_due(_utc(2026, 11, 30, 15, 0))            # 正股在交易：区间仓不留
    assert not cycle.range_entries_allowed(_utc(2026, 11, 30, 15, 0))


# ── 桥接 ──────────────────────────────────────────────────────────────────────

def test_range_cmd_is_post_only_with_attached_stop():
    detail = {"side": "buy", "posSide": "long", "sz": 6.57, "entry_price": 38.05, "stop_loss_price": 37.88}
    cmd = bridge.build_range_entry_cmd(INST, detail)
    assert cmd[cmd.index("--ordType") + 1] == "post_only" and cmd[cmd.index("--px") + 1] == "38.05"
    assert "--slTriggerPx=37.88" in cmd and "--slOrdPx=-1" in cmd and "-1" not in cmd and "--json" in cmd
    assert cmd[cmd.index("--sz") + 1] == "6.57" and cmd[cmd.index("--tdMode") + 1] == "isolated"


def test_parse_ord_id_and_place_range_entry():
    assert bridge.parse_ord_id('[{"ordId": "777", "sCode": "0"}]') == "777"
    assert bridge.parse_ord_id('[{"ordId": "777", "sCode": "51008", "sMsg": "余额不足"}]') is None
    assert bridge.parse_algo_id('[{"algoId": "A1", "sCode": "0"}]') == "A1"      # 原来的不受影响
    detail = {"side": "sell", "posSide": "short", "sz": 1, "entry_price": 38.39, "stop_loss_price": 38.56}
    assert bridge.place_range_entry(INST, detail, run=lambda c: '[{"ordId":"R9","sCode":"0"}]') == "R9"
    assert bridge.place_range_entry(INST, detail, run=lambda c: "Error: post_only") is None


# ── 周期 ──────────────────────────────────────────────────────────────────────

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
    return tmp_path


def _log(tmp_path):
    p = tmp_path / "auto_trade.log"
    return p.read_text(encoding="utf-8") if p.exists() else ""


PLAN_L = {"order_type": "区间单", "order_direction": "做多", "entry_price": 38.05, "stop_loss_price": 37.88,
          "take_profit_price": 38.22, "take_profit_price_2": 38.39, "expectancy_r": 0.052,
          "trade_confidence": 60, "estimated_win_rate": 60, "tier": "区间"}
PLAN_S = {"order_type": "区间单", "order_direction": "做空", "entry_price": 38.39, "stop_loss_price": 38.56,
          "take_profit_price": 38.22, "take_profit_price_2": 38.05, "expectancy_r": 0.051,
          "trade_confidence": 60, "estimated_win_rate": 60, "tier": "区间"}
RANGE = {"high": 38.46, "low": 37.98, "height": 0.48}


def _res(symbol="SOXL", outcome="trade", plans=None):
    return {"symbol": symbol, "outcome": outcome, "reason": "区间测试",
            "plans": ({"long": [dict(PLAN_L, range_tier="inner")], "short": [dict(PLAN_S, range_tier="inner")]}
                      if plans is None else plans),
            "range": dict(RANGE)}


def test_guards_let_range_orders_reverse_but_keep_the_cap(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "trend_state", lambda inst: ("up", 0.01))
    monkeypatch.setattr(cycle, "atr_pct", lambda inst: 0.004)
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 0.66, "margin": 25.0}])
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: [])
    monkeypatch.setattr(cycle, "all_positions", lambda: [{"posSide": "long", "pos": 0.66, "margin": 25.0}])
    monkeypatch.setattr(cycle, "usdt_avail", lambda: 1000.0)
    calls = []

    def fake_run(cmd, timeout=300):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="RANGE_ORD_ID=R1\n", stderr="")
    monkeypatch.setattr(cycle, "run", fake_run)
    soxl = cycle.POOL_BY_SYMBOL["SOXL"]
    dec = {"order_direction": "做空", "entry_price": 38.39, "stop_loss_price": 38.56, "take_profit_price": 38.22,
           "trade_confidence": 60}
    # 不是区间单：拿着多单再开空是对冲，ALLOW_HEDGE=False 拦下
    assert cycle.guards_and_execute(soxl, dec, rsb / "d.json", 25.0, 12.5, "股-区间") is None
    assert "对冲已关闭" in _log(rsb) and not calls
    # r3.14（用户 2026-11-30“两边同时挂单”）：区间单恢复 r3.0 反手豁免——拿着多单时上沿的空单照挂（反手），
    # 不按对冲拦、不市价、不重算保护单
    # SOXL now vetoes all additional exposure while a position exists.
    # Verify the earlier range reversal behavior on another stock as well.
    assert cycle.guards_and_execute(soxl, dec, rsb / "d.json", 25.0, 12.5, "股-区间", range_entry=True) is None
    assert not calls
    r = cycle.guards_and_execute(cycle.POOL_BY_SYMBOL["NVDA"], dec, rsb / "d.json",
                                 25.0, 12.5, "股-区间", range_entry=True)
    assert r is not None and r.stdout.startswith("RANGE_ORD_ID")
    assert "--range-entry" in calls[-1] and "--force-market" not in calls[-1] and "--recompute-protection" not in calls[-1]
    row = json.loads((rsb / "trade_journal.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert row["entry_mode"] == "range" and row["tier"] == "股-区间" and row["side"] == "short"
    # 同方向（做多）没有反向仓时也照常挂
    monkeypatch.setattr(cycle, "positions", lambda inst: [])
    r = cycle.guards_and_execute(soxl, dict(dec, order_direction="做多", entry_price=38.05, stop_loss_price=37.88),
                                 rsb / "d.json", 25.0, 12.5, "股-区间", range_entry=True)
    assert r.stdout.startswith("RANGE_ORD_ID") and "--range-entry" in calls[-1]
    # 总额度照样算：已用 25 + 还没成交的挂单 470 + 新增 12.5 > 500（r3.3 总额度 500）
    assert cycle.guards_and_execute(soxl, dec, rsb / "d.json", 25.0, 12.5, "股-区间", range_entry=True,
                                    reserved_margin=470.0) is None
    assert len(calls) == 2


@pytest.fixture
def placer(monkeypatch):
    calls = {"placed": [], "cancelled": []}

    def place(sym, plan, reserved=0.0, weight=1.0):
        calls["placed"].append((sym["symbol"], plan["order_direction"], plan["entry_price"], reserved, weight))
        return f"O{len(calls['placed'])}", (25.0 if plan["order_direction"] == "做多" else 12.5)
    monkeypatch.setattr(cycle, "place_range_order", place)
    monkeypatch.setattr(cycle, "_cancel_range_order",
                        lambda inst, o, why: calls["cancelled"].append((inst, o.get("ord_id"), why)) or True)
    monkeypatch.setattr(cycle, "_range_foreign", lambda inst, st, held, orders: (None, False))
    monkeypatch.setattr(cycle, "_sync_range", lambda inst, st, now: (st.setdefault("orders", {}),
                                                                     st.setdefault("filled", {}), ({}, []))[-1])
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)
    monkeypatch.setattr(cycle, "_order_detail", lambda inst, oid: {
        "ordId": oid, "accFillSz": "0",
        "state": "canceled" if any(c[1] == oid for c in calls["cancelled"]) else "live",
    })
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst, hours=2: 0)
    return calls


def test_register_places_both_sides_keeps_same_range_and_reprices(rsb, placer):
    # r3.14（用户 2026-11-30“两边同时挂单”）：两头都挂；同一个区间原样保留；只有挪动超过 10% 的那一边撤了重挂
    st = cycle.register_range_setups([_res()], now=1000.0)[INST]
    assert cycle.range_order_ids(INST) == {"O1", "O2"}
    assert st["orders"]["long"][0]["margin"] == 25.0 and st["orders"]["short"][0]["margin"] == 12.5
    assert placer["placed"][1][3] == 25.0                     # 第二边的预留里算上了第一边的 25（总额度不超）
    cycle.register_range_setups([_res()], now=1900.0)         # 同一个区间：两边原样保留
    assert len(placer["placed"]) == 2 and not placer["cancelled"]
    moved = _res(plans={"long": [dict(PLAN_L, range_tier="inner", entry_price=38.12)],
                        "short": [dict(PLAN_S, range_tier="inner")]})   # 多单挪 0.07 > 10%（0.048）
    st = cycle.register_range_setups([moved], now=2800.0)[INST]
    assert [c[1] for c in placer["cancelled"]] == ["O1"]      # 只有多单重挂，空单没动
    assert (st["orders"]["long"][0]["ord_id"], st["orders"]["long"][0]["px"]) == ("O3", 38.12)
    assert st["orders"]["short"][0]["ord_id"] == "O2"
    state = cycle.register_range_setups([_res(outcome="wait", plans={})], now=4600.0)
    assert INST not in state and {c[1] for c in placer["cancelled"]} == {"O1", "O2", "O3"}   # 不再是区间：两边都撤


def test_a_side_with_no_plan_whose_order_cannot_cancel_does_not_block_the_other(monkeypatch, rsb, placer):
    # r3.14（用户 2026-11-30“两边同时挂单”）：这一边本轮没计划、挂单又撤不掉（或刚成交）——留着下一轮再撤，
    # 不挡另一边照常挂（去掉 r3.2“换边要先撤掉旧单”的限制）
    cycle.register_range_setups([_res(plans={"long": [dict(PLAN_L, range_tier="inner")]})], now=1000.0)
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: False)   # 多单撤不掉（或刚成交）
    st = cycle.register_range_setups([_res(plans={"short": [dict(PLAN_S, range_tier="inner")]})], now=1900.0)[INST]
    assert "long" in st["orders"] and st["orders"]["short"][0]["ord_id"] == "O2"       # 多单留着、空单照挂
    assert len(placer["placed"]) == 2


def test_register_skips_foreign_cooldown_and_full_slots(monkeypatch, rsb, placer):
    cycle.register_range_setups([_res()], now=1000.0)
    monkeypatch.setattr(cycle, "_range_foreign",
                        lambda inst, st, held, orders: ("有不是区间系统开的空仓（50.0 张，可能是手动单）", True))
    assert INST not in cycle.register_range_setups([_res()], now=1900.0)       # 有手动单：撤掉自己的、不碰
    assert {c[1] for c in placer["cancelled"]} == {"O1", "O2"} and "不做区间" in _log(rsb)   # r3.14：两头都挂过、都撤
    monkeypatch.setattr(cycle, "_range_foreign", lambda inst, st, held, orders: (None, False))
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst, hours=2: 1)
    assert INST not in cycle.register_range_setups([_res()], now=2800.0)
    assert len(placer["placed"]) == 2 and "先停" in _log(rsb)
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst, hours=2: None)
    assert INST not in cycle.register_range_setups([_res()], now=3700.0)
    assert "查平仓记录失败" in _log(rsb)
    monkeypatch.setattr(cycle.trade_guard, "recent_losing_closes", lambda inst, hours=2: 0)
    cycle._save_range({k: {"orders": {"long": {"ord_id": k, "margin": 25.0}}, "filled": {}}
                       for k in ("TQQQ-USDT-SWAP", "NVDA-USDT-SWAP", "TSLA-USDT-SWAP")})
    assert INST not in cycle.register_range_setups([_res()], now=4600.0)        # 已有 3 个标的
    assert len(placer["placed"]) == 2 and ("上限" in _log(rsb) or "相关组" in _log(rsb))


def test_register_keeps_the_reversal_side_while_holding(rsb, placer):
    cycle._save_range({INST: {"symbol": "SOXL", "inst": INST, "orders": {"short": dict(OS)},
                              "filled": {"long": {"at": 500.0, "entry": 38.05}}}})
    st = cycle.register_range_setups([_res()], now=1000.0)[INST]
    # r3.14（用户 2026-11-30“两边同时挂单”）：拿着多单时，上沿的空单（反手）照留着、同方向不加
    assert placer["placed"] == [] and not placer["cancelled"]
    assert st["orders"]["short"][0]["ord_id"] == OS["ord_id"] and "long" in st["filled"]


def test_trigger_orders_reserve_range_margin_too(monkeypatch, rsb):
    cycle._save_range({INST: {"orders": {"long": {"ord_id": "O1", "margin": 25.0},
                                         "short": {"ord_id": "O2", "margin": 12.5}}, "filled": {}}})
    seen = []
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: seen.append(reserved) or ("A1", 50.0))
    trade = {"symbol": "SOL", "outcome": "trade", "setup": "H2", "system": "crypto",
             "plan": {"order_direction": "做多", "entry_price": 70.5, "stop_loss_price": 70.1,
                      "take_profit_price": 70.9, "take_profit_price_2": 71.3, "tier": "确认"}}
    cycle.register_rule_setups([trade], now=1000.0)
    assert seen == [37.5]


def test_range_foreign_detection(monkeypatch, rsb):
    st = {"orders": {"long": [{"ord_id": "O1"}]}, "filled": {}}
    short = {"short": {"posSide": "short", "pos": 50.0}}
    reason, hard = cycle._range_foreign(INST, st, short, [])
    assert "空仓" in reason and hard                                    # 没有区间单的方向有仓：手动的
    o1 = {"ordId": "O1", "side": "buy", "posSide": "long", "ordType": "post_only", "px": "38.05"}
    x9 = {"ordId": "X9", "side": "buy", "posSide": "long", "ordType": "limit", "px": "38.05"}
    reason, hard = cycle._range_foreign(INST, st, {}, [o1, x9])
    assert "X9" in reason and hard
    assert cycle._range_foreign(INST, st, {}, [o1]) == (None, False)
    lg = {"long": {"posSide": "long", "pos": 0.3}}
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.3)       # 两次查询之间刚成交：这轮不动、不撤
    reason, hard = cycle._range_foreign(INST, st, lg, [o1])
    assert "刚成交" in reason and not hard
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)       # 区间单没成交：同方向的仓是手动的
    reason, hard = cycle._range_foreign(INST, st, lg, [o1])
    assert "不是它开的" in reason and hard
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: None)      # 查不清：先不动一轮，下一轮按手动单
    st2 = {"orders": {"long": [{"ord_id": "O1"}]}, "filled": {}}
    assert cycle._range_foreign(INST, st2, lg, [o1])[1] is False
    reason, hard = cycle._range_foreign(INST, st2, lg, [o1])
    assert "按手动单处理" in reason and hard
    held = {"orders": {}, "filled": {"long": {"at": 1}}}
    tp = {"ordId": "T1", "side": "sell", "posSide": "long", "ordType": "post_only", "px": "38.22"}
    assert cycle._range_foreign(INST, held, {"long": {"posSide": "long", "pos": 0.66}}, [tp]) == (None, False)
    cycle._save_pending({INST: {"symbol": "SOXL", "algo_id": "A1"}})
    assert cycle._range_foreign(INST, held, {}, []) == ("顺势系统有待触发的突破单", True)


OL = {"ord_id": "O1", "px": 38.05, "sl": 37.88, "margin": 25.0}
OS = {"ord_id": "O2", "px": 38.39, "sl": 38.56, "margin": 12.5}
SUN = _utc(2026, 11, 29, 15, 0).timestamp()        # 周日 10:00 ET：区间时段，离周一 04:00 ET 还远


def _state(orders=None, filled=None):
    cycle._save_range({INST: {"symbol": "SOXL", "inst": INST, "orders": dict(orders or {}),
                              "filled": dict(filled or {})}})


@pytest.fixture
def ex(monkeypatch):
    """交易所的假状态：挂单、持仓；记录撤单和平仓。"""
    box = {"orders": [], "pos": [], "closed": [], "cancelled": [], "close_ok": True}
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: box["orders"])
    monkeypatch.setattr(cycle, "positions", lambda inst: box["pos"])
    monkeypatch.setattr(cycle.trade_guard, "close_position_market",
                        lambda inst, side, log: box["closed"].append(side) or box["close_ok"])
    monkeypatch.setattr(cycle, "_cancel_range_order",
                        lambda inst, o, why: box["cancelled"].append((o.get("ord_id"), why)) or True)
    box["owned"] = []
    box["fill"] = 0.0
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: box["fill"])
    monkeypatch.setattr(cycle.trade_guard, "mark_owned",
                        lambda inst, side, c_time, source: box["owned"].append((inst, side, c_time, source)))
    return box


def _st():
    return cycle._load_range().get(INST)


def test_manage_claims_fills_partial_fills_and_drops_missing(rsb, ex):
    _state({"long": OL, "short": OS})
    ex["orders"] = [{"ordId": "O2", "accFillSz": "0"}]
    ex["pos"] = [{"posSide": "long", "pos": 0.66, "margin": 25.0, "cTime": 1.0}]
    ex["fill"] = 0.66                                                   # O1 不在挂单里：查到成交了 0.66 张
    cycle.manage_range_orders(now=SUN)
    st = _st()
    assert st["filled"]["long"]["entry"] == 38.05 and list(st["orders"]) == ["short"]
    assert ex["owned"] == [(INST, "long", 1.0, "range")]          # 记下这是系统的仓
    assert "多单成交" in _log(rsb)
    _state({"long": OL})
    ex["orders"] = [{"ordId": "O1", "accFillSz": "0.3"}]
    ex["pos"] = [{"posSide": "long", "pos": 0.3, "margin": 11.0, "cTime": 1.0}]
    cycle.manage_range_orders(now=SUN)
    assert "long" in _st()["filled"] and "long" in _st()["orders"]           # 部分成交：剩下的继续挂
    _state({"long": OL})
    ex["orders"] = [{"ordId": "O1", "accFillSz": "0"}]                       # 单子一张没成交、却有多仓
    ex["pos"] = [{"posSide": "long", "pos": 5.0, "margin": 40.0, "cTime": 1.0}]
    cycle.manage_range_orders(now=SUN)
    assert not _st()["filled"]                                               # 不是区间系统的仓：不认领
    _state({"long": OL})
    ex["orders"], ex["pos"], ex["fill"] = [], [], 0.0               # 查到一张没成交：被拒或已撤
    cycle.manage_range_orders(now=SUN)
    assert _st() is None and "没成交就不在了" in _log(rsb)


def test_manage_reverse_closes_the_older_side(rsb, ex):
    _state({"short": OS}, {"long": {"at": SUN - 3600, "entry": 38.05}})
    ex["orders"], ex["fill"] = [], 0.33
    ex["pos"] = [{"posSide": "long", "pos": 0.33, "margin": 12.5, "cTime": 1000.0},
                 {"posSide": "short", "pos": 0.33, "margin": 12.5, "cTime": 2000.0}]
    cycle.manage_range_orders(now=SUN)
    assert ex["closed"] == ["long"] and list(_st()["filled"]) == ["short"]
    assert "反手：空单已成交，平掉先开的多单" in _log(rsb)


def test_manage_forgets_closed_positions(rsb, ex):
    _state({}, {"long": {"at": SUN - 600}})
    cycle.manage_range_orders(now=SUN)
    assert _st() is None and "多仓已平" in _log(rsb)


def test_manage_winds_down_before_the_underlying_trades(rsb, ex):
    held = [{"posSide": "long", "pos": 0.66, "margin": 25.0, "cTime": 1.0}]
    _state({"short": OS}, {"long": {"at": 1.0}})
    ex["orders"], ex["pos"] = [{"ordId": "O2", "accFillSz": "0"}], held
    cycle.manage_range_orders(now=_utc(2026, 11, 30, 8, 30).timestamp())     # 离 04:00 ET 30 分钟
    assert [c[0] for c in ex["cancelled"]] == ["O2"] and not ex["closed"] and "long" in _st()["filled"]
    cycle.manage_range_orders(now=_utc(2026, 11, 30, 8, 50).timestamp())     # 10 分钟：平仓
    assert ex["closed"] == ["long"] and _st() is None and "收尾平仓" in _log(rsb)
    _state({}, {"long": {"at": 1.0}})
    ex["close_ok"] = False
    cycle.manage_range_orders(now=_utc(2026, 11, 30, 15, 0).timestamp())     # 正股在交易，平不掉：留着重试
    assert "long" in _st()["filled"]


def test_manage_leaves_state_alone_when_queries_fail(rsb, ex, monkeypatch):
    _state({"long": OL})
    monkeypatch.setattr(cycle.trade_guard, "open_orders", lambda inst: None)
    cycle.manage_range_orders(now=SUN)
    assert _st()["orders"]["long"][0]["ord_id"] == "O1" and "查挂单/持仓失败" in _log(rsb)


def test_breaker_cancels_resting_entries(monkeypatch, rsb):
    _state({"long": OL, "short": OS})
    cycle._save_pending({"SOL-USDT-SWAP": {"symbol": "SOL", "algo_id": "A1"},
                         "ETH-USDT-SWAP": {"symbol": "ETH", "mode": "poll"}})
    cancelled = []
    monkeypatch.setattr(cycle, "_cancel_range_order", lambda inst, o, why: cancelled.append(o["ord_id"]) or True)
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.0)
    monkeypatch.setattr(cycle, "_cancel_trigger", lambda inst, st, why: cancelled.append(st["algo_id"]) or True)
    cycle.cancel_resting_entries("熔断：今天不再开新仓")
    assert sorted(cancelled) == ["A1", "O1", "O2"]
    assert cycle._load_range() == {} and list(cycle._load_pending()) == ["ETH-USDT-SWAP"]


def test_run_range_rules_logs_and_records(monkeypatch, rsb):
    seen = []

    def fake_run(cmd, timeout=300):
        seen.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([
            {"symbol": "SOXL", "outcome": "trade", "reason": "区间 37.98–38.46：多单挂 38.05",
             "plans": {"long": [dict(PLAN_L, range_tier="inner")]}, "range": RANGE, "engine": "brooks-v2", "setup": "区间"},
            {"symbol": "TQQQ", "outcome": "wait", "reason": "区间还没走出来", "plans": {}, "range": None}],
            ensure_ascii=False), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(cycle, "run", fake_run)
    cycle.run_range_rules(record=False)                             # 非 PA 轮次：照常判断，不写记录
    assert not (rsb / "rules_shadow.jsonl").exists()
    res = cycle.run_range_rules()
    assert [r["system"] for r in res] == ["stocks_range", "stocks_range"]
    assert "--range" in seen[0] and seen[0][seen[0].index("--timeframe") + 1] == "5m"
    specs = seen[0][seen[0].index("--out") + 2:]
    assert specs == [f"{item['symbol']}:{item['tick_sz']}" for item in cycle.POOL_STOCKS]
    rows = [json.loads(x) for x in (rsb / "rules_shadow.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["system"] == "stocks_range" and rows[0]["plan"] is None
    assert rows[0]["plans"]["long"][0]["entry_price"] == 38.05 and rows[1]["outcome"] == "wait"


def test_guard_keeps_range_orders_when_cleaning_stale_ones(monkeypatch):
    spec = importlib.util.spec_from_file_location("trade_guard_r30", ROOT / "trade_guard.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    old = (datetime.now(timezone.utc).timestamp() - 3 * 3600) * 1000
    monkeypatch.setattr(tg, "live_price", lambda inst: 38.2)
    monkeypatch.setattr(tg, "open_orders", lambda inst: [
        {"ordId": "O1", "side": "buy", "posSide": "long", "ordType": "post_only", "px": "38.05", "cTime": str(old)},
        {"ordId": "X9", "side": "buy", "posSide": "long", "ordType": "limit", "px": "38.05", "cTime": str(old)}])
    calls = []
    monkeypatch.setattr(tg, "_okx", lambda *a, timeout=60: calls.append(a) or (True, ""))
    assert tg.cancel_stale_orders(INST, lambda m: None, keep_ids={"O1"}) == ["X9"]
    assert tg.cancel_stale_orders(INST, lambda m: None) == ["O1", "X9"]       # 不传就和原来一样


def test_open_orders_include_partially_filled(monkeypatch):
    spec = importlib.util.spec_from_file_location("trade_guard_r30b", ROOT / "trade_guard.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    monkeypatch.setattr(tg, "_okx_json", lambda *a, timeout=60: [
        {"ordId": "A", "state": "live"}, {"ordId": "B", "state": "partially_filled", "accFillSz": "0.3"},
        {"ordId": "C", "state": "canceled"}, {"ordId": "D", "state": "filled"}])
    assert [o["ordId"] for o in tg.open_orders(INST)] == ["A", "B"]


def test_range_log_texts_match_funnel_patterns():
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    for text in ("[区间] 已挂", "单成交 @", "[区间] 反手", "[区间] 收尾平仓", "不做区间", "先停"):
        assert text in src, text


def test_analysis_keeps_range_rows_out_of_the_breakout_replay():
    spec = importlib.util.spec_from_file_location("analyze_r30", ROOT / "ops" / "analyze_data.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    rows = [{"system": "stocks_range", "outcome": "trade", "inst": INST, "plan": None, "epoch": 1.0,
             "range": {"high": 38.46, "low": 37.98}},
            {"system": "stocks_range", "outcome": "wait", "reason": "区间还没走出来：上沿碰了 1 次"}]
    assert an.rules_stats(rows, {}, {})["n"] == 0
    rs = an.range_stats(rows)
    assert rs["n"] == 2 and rs["ranges"] == 1 and rs["outcomes"] == {"trade": 1, "wait": 1}
    src = (ROOT / "ops" / "analyze_data.py").read_text(encoding="utf-8")
    assert "股票区间系统" in src and 'k != "股-区间"' in src


# ── 防护只管系统单，不碰手动单（用户 2026-11-30 定）────────────────────────────────────────

def _guard(monkeypatch, tmp_path, rows=None, state=None):
    """真实的 trade_guard（各自一份，成交缓存不串），OKX 查询按命令返回 rows 里的假数据，写操作记下来。"""
    spec = importlib.util.spec_from_file_location(f"tg_owner_{tmp_path.name}", ROOT / "trade_guard.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    tmp_path.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(tg, "STATE_FILE", tmp_path / "trade_state.json")
    if state:
        tg.save_state(state)
    rows = rows or {}

    def okx_json(*args, timeout=60):
        for key, val in rows.items():
            if args[:len(key)] == key:
                return val
        return []
    calls = []
    monkeypatch.setattr(tg, "_okx_json", okx_json)
    monkeypatch.setattr(tg, "_okx", lambda *a, timeout=60: calls.append(a) or (True, ""))
    monkeypatch.setattr(tg, "live_price", lambda inst: 38.2)
    return tg, calls


MANUAL_SHORT = {"posSide": "short", "pos": "50", "avgPx": "38.40", "margin": "38", "cTime": "5000000"}
MANUAL_FILLS = [{"posSide": "short", "side": "sell", "tag": "", "ts": "5000000", "fillSz": "50"}]


def test_position_owner(monkeypatch, tmp_path):
    tg, _ = _guard(monkeypatch, tmp_path, {("swap", "fills"): MANUAL_FILLS})
    assert tg.position_owner(INST, {"posSide": "short", "cTime": 5000000, "avgPx": 38.4}) == "manual"
    tg.mark_owned(INST, "short", 5001000, "range")                    # 周期记过：开仓时间对得上就是系统的
    assert tg.position_owner(INST, {"posSide": "short", "cTime": 5000000, "avgPx": 38.4}) == "system"
    tg2, _ = _guard(monkeypatch, tmp_path / "b", {("swap", "fills"): [
        {"posSide": "long", "side": "buy", "tag": "CLI", "ts": "7000000"},
        {"posSide": "long", "side": "buy", "tag": "", "ts": "3000000"}]})   # 更早那笔属于以前的仓
    assert tg2.position_owner(INST, {"posSide": "long", "cTime": 7000000, "avgPx": 38.05}) == "system"
    assert tg2.position_owner(INST, {"posSide": "short", "cTime": 7000000, "avgPx": 38.4}) == "manual"
    tg3, _ = _guard(monkeypatch, tmp_path / "c", {("swap", "fills"): []},   # 成交里看不到这笔仓：按下单计划认
                    state={"plans": {"k": {"instId": INST, "posSide": "long", "entry": 38.05}}})
    assert tg3.position_owner(INST, {"posSide": "long", "cTime": 7000000, "avgPx": 38.07}) == "system"
    assert tg3.position_owner(INST, {"posSide": "long", "cTime": 7000000, "avgPx": 38.6}) == "manual"
    tg4, _ = _guard(monkeypatch, tmp_path / "d", {("swap", "fills"): None},   # 成交查询失败：认不出，这轮不动
                    state={"plans": {"k": {"instId": INST, "posSide": "long", "entry": 38.05}}})
    assert tg4.position_owner(INST, {"posSide": "long", "cTime": 7000000, "avgPx": 38.07}) == "unknown"
    tg5, _ = _guard(monkeypatch, tmp_path / "e", {("swap", "fills"): [   # 别的标的的成交不算
        {"instId": "ETH-USDT-SWAP", "posSide": "short", "side": "sell", "tag": "CLI", "ts": "5000000"}]})
    assert tg5.position_owner(INST, {"posSide": "short", "cTime": 5000000, "avgPx": 38.4}) == "manual"


def test_is_system_order():
    spec = importlib.util.spec_from_file_location("tg_sys", ROOT / "trade_guard.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    assert tg.is_system_order({"tag": "CLI"}) and tg.is_system_order({})          # 没有 tag 字段按系统（兼容）
    assert not tg.is_system_order({"tag": ""}) and not tg.is_system_order({"tag": "app"})


def test_stale_cleanup_leaves_manual_orders(monkeypatch, tmp_path):
    tg, calls = _guard(monkeypatch, tmp_path)
    old = str((datetime.now(timezone.utc).timestamp() - 3 * 3600) * 1000)
    monkeypatch.setattr(tg, "open_orders", lambda inst: [
        {"ordId": "M1", "side": "buy", "posSide": "long", "ordType": "limit", "px": "38.05", "cTime": old, "tag": ""},
        {"ordId": "S1", "side": "buy", "posSide": "long", "ordType": "limit", "px": "38.05", "cTime": old, "tag": "CLI"}])
    assert tg.cancel_stale_orders(INST, lambda m: None) == ["S1"]


def test_reconcile_leaves_manual_positions_and_their_orders(monkeypatch, tmp_path):
    algos = [{"algoId": "SL1", "posSide": "short", "slTriggerPx": "38.78", "sz": "50", "state": "live",
              "cTime": "6000000", "tag": "CLI"},               # 以前系统补挂在手动空单上的止损（开仓之后挂的）
             {"algoId": "TP1", "posSide": "short", "tpTriggerPx": "37.82", "sz": "30", "state": "live",
              "cTime": "6000000", "tag": "CLI"},
             {"algoId": "U1", "posSide": "long", "tpTriggerPx": "40", "sz": "1", "state": "live",
              "tag": ""},                                         # 用户自己挂的、没有对应仓位
             {"algoId": "O1", "posSide": "long", "slTriggerPx": "37", "sz": "1", "state": "live",
              "tag": "CLI"}]                                      # 系统的孤儿单：撤
    tg, calls = _guard(monkeypatch, tmp_path, {("account", "positions"): [MANUAL_SHORT],
                                               ("swap", "algo", "orders"): algos,
                                               ("swap", "orders"): [], ("swap", "fills"): MANUAL_FILLS})
    tg.reconcile_algos(INST, lambda m: None, 0.01)
    touched = [c[c.index("--algoId") + 1] for c in calls if "--algoId" in c]
    assert touched == ["O1"]


def test_attach_time_stop_and_breakeven_skip_manual_positions(monkeypatch, tmp_path):
    old_short = dict(MANUAL_SHORT, cTime=str((datetime.now(timezone.utc).timestamp() - 9 * 3600) * 1000))
    fills = [dict(MANUAL_FILLS[0], ts=old_short["cTime"])]
    tg, calls = _guard(monkeypatch, tmp_path, {("account", "positions"): [old_short],
                                               ("swap", "algo", "orders"): [], ("swap", "orders"): [],
                                               ("swap", "fills"): fills},
                       state={"positions": {f"{INST}|short": {"entry": 38.4, "sz": 100, "sl": 38.78}}})
    logs = []
    closed = []
    monkeypatch.setattr(tg, "close_position_market", lambda inst, side, log: closed.append(side) or True)
    assert tg.attach_missing_oco(INST, 0.01, logs.append, None, 0.01) == []
    tg.close_stale_positions(INST, logs.append)                       # 持仓 9 小时：手动的不做时间止损
    tg.move_sl_to_breakeven(INST, logs.append)                        # 张数只剩记录的一半：手动的也不移
    assert not calls and not closed and any("手动单" in m for m in logs)


def test_flat_before_close_leaves_manual_stock_positions(monkeypatch, rsb):
    today = _utc(2026, 11, 30, 14, 30).timestamp() * 1000 + 3600e3
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "short", "pos": 50.0, "margin": 38.0,
                                                           "cTime": today, "avgPx": 38.4}] if inst == INST else [])
    closed = []
    monkeypatch.setattr(cycle.trade_guard, "close_position_market", lambda inst, side, log: closed.append(side))
    monkeypatch.setattr(cycle.trade_guard, "position_owner", lambda inst, q: "manual")
    cycle.flat_stocks_before_close(_utc(2026, 11, 30, 20, 50))
    assert not closed and "手动单），不平" in _log(rsb)

    def broken(inst, q):
        raise RuntimeError("查成交失败")
    monkeypatch.setattr(cycle.trade_guard, "position_owner", broken)
    cycle.flat_stocks_before_close(_utc(2026, 11, 30, 20, 50))       # 判断不了归属：按手动单，不碰
    assert not closed


def test_trigger_fill_marks_the_position_as_system(monkeypatch, rsb, verified_trigger):
    verified_trigger("SOL-USDT-SWAP", "A1", "long", 1, 1060000)
    monkeypatch.setattr(cycle, "place_rule_trigger", lambda sym, st, reserved=0.0: ("A1", 50.0))
    trade = {"symbol": "SOL", "outcome": "trade", "setup": "H2", "system": "crypto",
             "plan": {"order_direction": "做多", "entry_price": 70.5, "stop_loss_price": 70.1,
                      "take_profit_price": 70.9, "take_profit_price_2": 71.3, "tier": "确认"}}
    cycle.register_rule_setups([trade], now=1000.0)
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: set())
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 1.0, "margin": 50.0,
                                                           "cTime": 1060000.0, "avgPx": 70.5}])
    owned = []
    monkeypatch.setattr(cycle.trade_guard, "mark_owned", lambda *a: owned.append(a))
    cycle.process_rule_triggers(now=1060.0)
    assert owned == [("SOL-USDT-SWAP", "long", 1060000.0, "trigger", 1.0, ["child"])]


# ── r3.1 发布前审查修正 ─────────────────────────────────────────────────────────────

def test_sync_settles_vanished_orders_by_their_final_fill(rsb, ex):
    o = dict(OL, placed=SUN - 600)
    _state({"long": o})
    ex["orders"], ex["pos"] = [], [{"posSide": "long", "pos": 0.66, "margin": 25.0, "cTime": (SUN - 300) * 1000}]
    ex["fill"] = None                                                    # 查不到最终状态：先留着
    cycle.manage_range_orders(now=SUN)
    assert _st()["orders"]["long"][0]["gone_checks"] == 1 and not _st()["filled"]
    cycle.manage_range_orders(now=SUN)
    cycle.manage_range_orders(now=SUN)                                    # 第 3 轮：有挂单之后开的多仓 → 按成交认
    st = _st()
    assert "long" not in st["orders"] and st["filled"]["long"]["cTime"] == (SUN - 300) * 1000
    assert ex["owned"] == [(INST, "long", (SUN - 300) * 1000, "range")]


def test_sync_does_not_claim_a_position_opened_before_the_order(rsb, ex):
    _state({"long": dict(OL, placed=SUN - 600)})
    ex["orders"] = [{"ordId": "O1", "accFillSz": "0.3"}]
    ex["pos"] = [{"posSide": "long", "pos": 5.0, "margin": 40.0, "cTime": (SUN - 7200) * 1000}]   # 挂单前就有的仓
    cycle.manage_range_orders(now=SUN)
    assert not _st()["filled"]


def test_sync_forgets_a_side_when_the_position_was_replaced(rsb, ex):
    _state({}, {"long": {"at": SUN - 3600, "cTime": (SUN - 3600) * 1000}})
    ex["pos"] = [{"posSide": "long", "pos": 1.0, "margin": 25.0, "cTime": (SUN - 60) * 1000}]   # 换成了一笔新仓
    cycle.manage_range_orders(now=SUN)
    assert _st() is None and "开仓时间变了" in _log(rsb)
    _state({}, {"long": {"at": SUN - 3600, "cTime": (SUN - 3600) * 1000}})
    ex["pos"] = [{"posSide": "long", "pos": 1.0, "margin": 25.0, "cTime": (SUN - 3600) * 1000}]
    ex["closed"].clear()
    cycle.manage_range_orders(now=_utc(2026, 11, 30, 8, 50).timestamp())   # 收尾：只平还是原来那笔的
    assert ex["closed"] == ["long"]


def test_cancel_after_a_partial_fill_claims_it(monkeypatch, rsb, ex):
    st = {"orders": {"long": [dict(OL, placed=SUN - 600)]}, "filled": {}}
    ex["fill"] = 0.3
    ex["pos"] = [{"posSide": "long", "pos": 0.3, "margin": 11.0, "cTime": (SUN - 60) * 1000}]
    assert cycle._drop_range_order(INST, st, "long", st["orders"]["long"][0], "测试", SUN)
    assert not st["orders"] and st["filled"]["long"]["cTime"] == (SUN - 60) * 1000
    st = {"orders": {"long": [dict(OL)]}, "filled": {}}
    ex["fill"] = None                                                    # 撤掉了但查不到成交量：留着下一轮对账
    assert not cycle._drop_range_order(INST, st, "long", st["orders"]["long"][0], "测试", SUN)
    assert "long" in st["orders"]


def test_register_survives_one_bad_instrument(monkeypatch, rsb, placer):
    def place_sides(sym, st, plans, rng, state, now):
        if sym["symbol"] == "SOXL":
            raise RuntimeError("查询超时")
        st["orders"]["long"] = [{"ord_id": "T1", "px": 50.0, "margin": 25.0}]
    monkeypatch.setattr(cycle, "_place_range_sides", place_sides)
    state = cycle.register_range_setups([_res("SOXL"), _res("TQQQ")], now=1000.0)
    assert "TQQQ-USDT-SWAP" in state and INST not in state and "登记异常" in _log(rsb)
    assert "TQQQ-USDT-SWAP" in cycle._load_range()


def test_trigger_fills_are_marked_before_protection(monkeypatch, rsb, verified_trigger):
    verified_trigger("SOL-USDT-SWAP", "A1", "long", 1, 1030000)
    cycle._save_pending({"SOL-USDT-SWAP": {"symbol": "SOL", "side": "long", "algo_id": "A1", "created": 1000.0},
                         "ETH-USDT-SWAP": {"symbol": "ETH", "side": "short", "algo_id": "A2", "created": 1000.0}})
    monkeypatch.setattr(cycle, "_pending_trigger_ids", lambda inst: {"A2"})       # SOL 的触发单没了，ETH 的还在
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 1.0, "cTime": 1030000.0},
                                                           {"posSide": "short", "pos": 1.0, "cTime": 500000.0}])
    owned = []
    monkeypatch.setattr(cycle.trade_guard, "mark_owned", lambda *a: owned.append(a))
    cycle.mark_trigger_fills()
    assert owned == [("SOL-USDT-SWAP", "long", 1030000.0, "trigger", 1.0, ["child"])]
    assert set(cycle._load_pending()) == {"SOL-USDT-SWAP", "ETH-USDT-SWAP"}       # 只记录，不改待触发单
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    body = src[src.index("def main():"):]
    assert body.index("mark_trigger_fills()") < body.index("cancel_stale_orders(")


def test_poll_fallback_counts_resting_entries(monkeypatch, rsb):
    cycle._save_range({INST: {"orders": {"long": {"ord_id": "O1", "margin": 25.0}}, "filled": {}}})
    cycle._save_pending({"ETH-USDT-SWAP": {"symbol": "ETH", "algo_id": "A1", "margin": 50.0}})
    seen = []
    monkeypatch.setattr(cycle, "_rule_order_context", lambda sym, st, t: ({"order_direction": "做多"}, rsb / "d.json",
                                                                           "币-确认", 0.5))
    monkeypatch.setattr(cycle, "guards_and_execute", lambda *a, **kw: seen.append(kw.get("reserved_margin")))
    cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], {"side": "long"})
    assert seen == [75.0]


def test_guard_only_touches_its_own_orders_on_system_positions(monkeypatch, tmp_path):
    pos = [{"posSide": "long", "pos": "0.5", "avgPx": "38.05", "margin": "12", "cTime": "9000"}]
    fills = [{"posSide": "long", "side": "buy", "tag": "CLI", "ts": "9000"}]
    algos = [{"algoId": "SYS", "posSide": "long", "slTriggerPx": "37.88", "sz": "1", "state": "live",
              "cTime": "9500", "tag": ""},        # 区间单附带的止损（没带 tag，但价位是计划止损）
             {"algoId": "USR", "posSide": "long", "slTriggerPx": "37.5", "sz": "1", "state": "live",
              "cTime": "9600", "tag": ""},        # 用户自己加的止损
             {"algoId": "ORPH", "posSide": "short", "slTriggerPx": "38.56", "sz": "1", "state": "live",
              "tag": ""},                            # 空单已平、附带止损成了孤儿（价位是计划止损）
             {"algoId": "UORPH", "posSide": "short", "slTriggerPx": "39", "sz": "1", "state": "live",
              "tag": ""}]                            # 用户自己的、没有对应仓位
    state = {"plans": {"a": {"instId": INST, "posSide": "long", "entry": 38.05, "sl": 37.88, "tp1": 38.22},
                       "b": {"instId": INST, "posSide": "short", "entry": 38.39, "sl": 38.56, "tp1": 38.22}}}
    tg, calls = _guard(monkeypatch, tmp_path, {("account", "positions"): pos, ("swap", "algo", "orders"): algos,
                                               ("swap", "orders"): [], ("swap", "fills"): fills}, state=state)
    tg.reconcile_algos(INST, lambda m: None, 0.01)
    cancelled = [c[c.index("--algoId") + 1] for c in calls if c[:3] == ("swap", "algo", "cancel")]
    amended = [c[c.index("--algoId") + 1] for c in calls if c[:3] == ("swap", "algo", "amend")]
    # P1-5（r3.24 审计）：无持仓方向的孤儿算法单只认 CLI tag 才撤；ORPH 没带 tag、只是止损价巧合匹配残留计划 →
    # 不再撤（可能是用户的单，"绝不碰手动单"优先；真·系统附带止损在仓位平掉时交易所已自动清理）。用户两张(USR/UORPH)照旧不碰。
    assert cancelled == [] and amended == ["SYS"]
    assert tg._ours_algo({"tag": "", "slTriggerPx": "37.88"}, INST, "long")   # 有持仓侧的保留逻辑仍按价位认（_ours_algo 未改）
    assert not tg._ours_algo({"tag": "", "slTriggerPx": "37.5"}, INST, "long")


def test_unknown_owner_is_left_alone_this_round(monkeypatch, tmp_path):
    pos = [{"posSide": "long", "pos": "1", "avgPx": "38.05", "margin": "25", "cTime": "9000"}]
    tg, calls = _guard(monkeypatch, tmp_path, {("account", "positions"): pos, ("swap", "algo", "orders"): [],
                                               ("swap", "orders"): [], ("swap", "fills"): None})
    logs = []
    assert tg.attach_missing_oco(INST, 0.01, logs.append, None, 0.01) == [] and not calls
    assert any("认不出" in m for m in logs)


# ── 成交量（用户 2026-11-30：“那把成交量先加上，买卖盘后面再看”）────────────────────────────

def _with_k1_volume(frame, v):
    k1 = frame.bars[0]
    bars = (KlineBar(seq=k1.seq, ts_open=k1.ts_open, open=k1.open, high=k1.high, low=k1.low, close=k1.close,
                     volume=v, closed=True),) + tuple(frame.bars[1:])
    return KlineFrame(symbol=frame.symbol, timeframe=frame.timeframe, bars=bars, indicators=frame.indicators,
                      snapshot_ts_local_ms=1)


def test_volume_state():
    vs = br.volume_state(_with_k1_volume(_frame(_rows()), 3.0).bars)
    assert vs == {"k1": 3.0, "base": 1.0, "bars": 20, "ratio": 3.0}
    assert br.volume_state(_with_k1_volume(_frame(_rows()), 0.0).bars)["ratio"] == 0.0


def test_volume_push_pulls_the_order_on_that_edge(pa):
    up = _rows(last=(99.9, 100.3, 99.85, 100.2))                        # K1 阳线、收在区间里
    res = br.decide_range(_with_k1_volume(_frame(up), 2.5), 0.01)
    assert list(res["plans"]) == ["long"] and "放量 2.5 倍冲向上沿" in res["reason"]
    assert res["volume"]["ratio"] == 2.5
    down = _rows(last=(100.1, 100.15, 99.7, 99.8))                      # K1 阴线
    assert list(br.decide_range(_with_k1_volume(_frame(down), 2.5), 0.01)["plans"]) == ["short"]
    res = br.decide_range(_with_k1_volume(_frame(up), 1.9), 0.01)    # 没放量：没有冲边，r3.14 两头都挂
    assert "冲向" not in res["reason"] and len(res["plans"]) == 2


# ── r3.1 审查修正（二）─────────────────────────────────────────────────────────────

def test_claim_refuses_a_merged_position(monkeypatch, rsb, ex):
    mixed = []
    monkeypatch.setattr(cycle.trade_guard, "mark_mixed", lambda *a: mixed.append(a))
    _state({"long": dict(OL, placed=SUN - 600), "short": dict(OS, placed=SUN - 600)})
    ex["orders"] = [{"ordId": "O2", "accFillSz": "0"}]                # 多单成交 0.66 张，空单还挂着、没成交
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: {"O1": 0.66, "O2": 0.0}[oid])
    ex["pos"] = [{"posSide": "long", "pos": 5.66, "margin": 60.0, "cTime": (SUN - 60) * 1000}]   # 仓却有 5.66 张
    cycle.manage_range_orders(now=SUN)
    assert _st() is None and not ex["owned"] and "混了别的仓" in _log(rsb)
    assert mixed == [(INST, "long", (SUN - 60) * 1000)] and [c[0] for c in ex["cancelled"]] == ["O2"]   # 撤出：空单也撤


def test_plans_of_live_range_orders_are_not_pruned(monkeypatch, tmp_path):
    tg, _ = _guard(monkeypatch, tmp_path)
    monkeypatch.setattr(tg, "BASE", tmp_path)
    (tmp_path / "range_state.json").write_text(json.dumps({INST: {"orders": {"long": {"ord_id": "O1", "px": 38.05}},
                                                                    "filled": {"short": {"entry": 38.39}}}}), encoding="utf-8")
    assert tg._range_keeps_plan({"instId": INST, "posSide": "long", "entry": 38.05})
    assert tg._range_keeps_plan({"instId": INST, "posSide": "short", "entry": 38.39})
    assert not tg._range_keeps_plan({"instId": INST, "posSide": "long", "entry": 38.1})
    assert not tg._range_keeps_plan({"instId": "ETH-USDT-SWAP", "posSide": "long", "entry": 38.05})


def test_market_fallback_cannot_claim_by_position_time_alone(monkeypatch, rsb):
    monkeypatch.setattr(cycle, "_rule_order_context", lambda sym, st, t: ({"order_direction": "做多"}, rsb / "d.json",
                                                                           "币-确认", 0.5))
    monkeypatch.setattr(cycle, "guards_and_execute", lambda *a, **kw: SimpleNamespace(stdout="", returncode=0))
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 1.0, "cTime": time.time() * 1000}])
    owned = []
    monkeypatch.setattr(cycle.trade_guard, "mark_owned", lambda *a: owned.append(a))
    cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], {"side": "long"})
    assert owned == []
    owned.clear()
    monkeypatch.setattr(cycle, "positions", lambda inst: [{"posSide": "long", "pos": 1.0, "cTime": 777.0}])   # 以前就有的仓
    cycle.execute_rule_setup(cycle.POOL_BY_SYMBOL["SOL"], {"side": "long"})
    assert owned == []


def test_breaker_status_and_only_a_real_trip_cancels_entries(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("tg_breaker", ROOT / "trade_guard.py")
    tg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tg)
    monkeypatch.setattr(tg, "BREAKER_OVERRIDE_FILE", tmp_path / "no_override.json")   # r3.2.3：不读当天的熔断取消开关
    for pnl, want in ((None, "unknown"), (-91.0, "tripped"), (-10.0, "ok")):
        monkeypatch.setattr(tg, "daily_realized_pnl", lambda ids, v=pnl: v)
        assert tg.breaker_status([INST], lambda m: None) == want
        assert tg.breaker_tripped([INST], lambda m: None) is (want != "ok")
    src = (ROOT / "auto_trade_cycle.py").read_text(encoding="utf-8")
    i = src.index("status = trade_guard.breaker_status")
    block = src[i:i + 1200]
    assert block.index('if status == "tripped"') < block.index("cancel_resting_entries") < block.index('if status != "ok"')


def test_orders_not_refreshed_by_the_engine_are_cancelled(rsb, ex):
    _state({"long": dict(OL, placed=SUN - 3600)})
    st = cycle._load_range()
    st[INST]["refreshed"] = SUN - 31 * 60                               # 引擎 31 分钟没更新这个标的
    cycle._save_range(st)
    ex["orders"] = [{"ordId": "O1", "accFillSz": "0"}]
    cycle.manage_range_orders(now=SUN)
    assert [c[0] for c in ex["cancelled"]] == ["O1"] and _st() is None
    _state({"long": dict(OL, placed=SUN - 600)})
    ex["cancelled"].clear()
    cycle.manage_range_orders(now=SUN)                                    # 10 分钟前挂的：不撤
    assert not ex["cancelled"]


# ── r3.1 审查修正（三）─────────────────────────────────────────────────────────────

def test_one_swing_in_the_middle_is_not_a_range(pa):
    # 中间一段在 99–101 来回，前后都是 100 附近的平盘：上下沿只在中间碰过（按一半切会过关，按三分之一不过）
    flat = [(100.0, 100.2, 99.8, 100.0)] * 38
    rows = flat + _rows(blocks=1) + flat
    res = br.decide_range(_frame(rows), 0.01)
    assert res["outcome"] == "wait" and "没有横盘走满" in res["reason"]


def test_range_main_fetches_enough_bars(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(pa_rules_run.pa_headless_run, "fetch_frame",
                        lambda sym, tf, bars, src: seen.append((sym, tf, bars)) or (_frame(_rows()), None))
    monkeypatch.setattr(br, "decide_range", lambda f, tick=None: {"outcome": "wait", "plans": {}})
    out = tmp_path / "r.json"
    assert pa_rules_run.main(["--range", "--range-mode", "fixed60", "--timeframe", "5m",
                              "--out", str(out), "SOXL:0.01"]) == 0
    assert seen == [("SOXL", "5m", 160)] and json.loads(out.read_text(encoding="utf-8"))[0]["symbol"] == "SOXL"


@pytest.mark.parametrize("now, inside, mins", [
    (_utc(2026, 10, 31, 15, 0), True, 2520.0),    # 夏令时结束那个周末：周六 → 周一 04:00 EST（09:00 UTC），按 UTC 算 42 小时
    (_utc(2027, 1, 18, 15, 0), True, 1080.0),     # 周一休市（马丁·路德·金纪念日）→ 周二 04:00 ET
    (_utc(2026, 12, 24, 22, 30), True, 4950.0),   # 平安夜提前收盘 17:30 ET 起，圣诞休市 → 下周一 04:00 ET（82.5 小时）
    (_utc(2026, 12, 2, 1, 0), True, 480.0),       # 正好 20:00 ET：盘后刚结束，进区间时段
    (_utc(2026, 12, 2, 9, 0), False, 0.0),        # 正好 04:00 ET：盘前开始，出区间时段
])
def test_range_window_edge_cases(now, inside, mins):
    assert cycle.range_window(now) == (inside, pytest.approx(mins))


def test_range_window_without_timezone_data(monkeypatch):
    import zoneinfo

    def broken(name):
        raise zoneinfo.ZoneInfoNotFoundError(name)
    monkeypatch.setattr(zoneinfo, "ZoneInfo", broken)
    assert cycle.range_window(_utc(2026, 11, 28, 15, 0)) == (False, None)
    assert cycle.range_flatten_due(_utc(2026, 11, 28, 15, 0)) and not cycle.range_entries_allowed(_utc(2026, 11, 28, 15, 0))


def test_switching_crypto_range_off_winds_it_down(monkeypatch, rsb, ex):
    eth = "ETH-USDT-SWAP"
    cycle._save_range({eth: {"orders": {"short": {"ord_id": "E1", "px": 1660.0, "margin": 12.5}},
                             "filled": {"long": {"at": 1.0}}}})
    ex["orders"] = [{"ordId": "E1", "accFillSz": "0"}]
    ex["pos"] = [{"posSide": "long", "pos": 1.0, "margin": 25.0, "cTime": 1.0}]
    monkeypatch.setattr(cycle, "RANGE_CRYPTO_ENABLED", False)
    cycle.manage_range_orders(now=SUN)
    assert [c[0] for c in ex["cancelled"]] == ["E1"] and ex["closed"] == ["long"] and cycle._load_range() == {}


def test_signal_off_stops_new_range_orders(monkeypatch, rsb, ex):
    _state({"long": dict(OL, placed=SUN - 60)})
    ex["orders"] = [{"ordId": "O1", "accFillSz": "0"}]
    monkeypatch.setattr(cycle, "SIGNAL_SOURCE", "off")
    cycle.manage_range_orders(now=SUN)
    assert [c[0] for c in ex["cancelled"]] == ["O1"]


def test_bridge_lets_far_range_orders_through(monkeypatch, tmp_path):
    src = (ROOT / "pa_agent_bridge_live_soxl.py").read_text(encoding="utf-8")
    assert "elif not args.force_market and not args.range_entry:" in src


def test_journal_links_late_range_fills():
    spec = importlib.util.spec_from_file_location("analyze_r31b", ROOT / "ops" / "analyze_data.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    pos = [{"instId": INST, "posSide": "short", "cTime": str(int((1000 + 5 * 3600) * 1000)), "openAvgPx": "38.39"}]
    rng = [{"inst": INST, "side": "short", "epoch": 1000.0, "tier": "股-区间", "entry_mode": "range", "entry": 38.39}]
    trig = [{"inst": INST, "side": "short", "epoch": 1000.0, "tier": "股-确认", "entry_mode": "trigger"}]
    assert an.link_journal(pos, rng, 120)[0]["tier"] == "股-区间"
    assert an.link_journal(pos, trig, 120) == {}                         # 别的单还是 130 分钟的规矩


# ── r3.1 复审修正 ──────────────────────────────────────────────────────────────────

def test_volume_push_only_counts_when_heading_to_that_edge(pa):
    low_bounce = _rows(last=(99.3, 99.8, 99.25, 99.7))                  # 放量阳线，但收在区间下半部：不算冲上沿
    res = br.decide_range(_with_k1_volume(_frame(low_bounce), 3.0), 0.01)
    assert "冲向上沿" not in res["reason"] and "放量" not in res["reason"]   # 没有因为放量撤掉上沿
    assert res["outcome"] == "trade" and len(res["plans"]) == 2           # r3.14：没冲边，两头都挂


def test_thin_market_volume_does_not_trigger():
    rows = _frame(_rows())
    bars = tuple(KlineBar(seq=b.seq, ts_open=b.ts_open, open=b.open, high=b.high, low=b.low, close=b.close,
                          volume=(5.0 if i == 0 else 0.0 if i <= 12 else 1.0), closed=True)
                 for i, b in enumerate(rows.bars))
    assert br.volume_state(bars)["ratio"] is None                       # 前 20 根多数没成交：中位数 0，不判断


def test_late_range_link_needs_the_same_price():
    spec = importlib.util.spec_from_file_location("analyze_r31c", ROOT / "ops" / "analyze_data.py")
    an = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(an)
    rng = [{"inst": INST, "side": "long", "epoch": 1000.0, "tier": "股-区间", "entry_mode": "range", "entry": 38.05}]
    later = str(int((1000 + 30 * 3600) * 1000))
    manual = [{"instId": INST, "posSide": "long", "cTime": later, "openAvgPx": "38.42"}]   # 一天后的手动单
    ours = [{"instId": INST, "posSide": "long", "cTime": later, "openAvgPx": "38.05"}]
    assert an.link_journal(manual, rng, 120) == {} and an.link_journal(ours, rng, 120)[0]["tier"] == "股-区间"


def test_mixed_positions_are_left_alone(monkeypatch, tmp_path):
    tg, calls = _guard(monkeypatch, tmp_path, {("swap", "fills"): [
        {"posSide": "long", "side": "buy", "tag": "CLI", "ts": "9000"}]})
    p = {"posSide": "long", "cTime": 9000, "avgPx": 38.1}
    assert tg.position_owner(INST, p) == "system"
    tg.mark_mixed(INST, "long", 9000)
    assert tg.position_owner(INST, p) == "manual"


def test_foreign_check_hard_when_a_fresh_fill_is_smaller_than_the_position(monkeypatch, rsb):
    st = {"orders": {"long": [{"ord_id": "O1", "soft_once": True}], "short": [{"ord_id": "O2", "soft_once": True}]},
          "filled": {}}
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: 0.3)
    reason, hard = cycle._range_foreign(INST, st, {"long": {"posSide": "long", "pos": 5.3}}, [])
    assert hard and "混了别的仓" in reason
    assert "soft_once" not in st["orders"]["short"][0] and st["orders"]["long"][0]["soft_once"]   # 没仓的方向清掉标记


def test_refresh_stamp_only_after_a_clean_pass(monkeypatch, rsb, placer):
    def boom(sym, st, plans, rng, state, now):
        st["orders"]["long"] = [{"ord_id": "B1", "px": 38.05, "margin": 25.0}]
        raise KeyError("plan")
    monkeypatch.setattr(cycle, "_place_range_sides", boom)
    state = cycle.register_range_setups([_res()], now=1000.0)
    assert "refreshed" not in state[INST]                                # 出错的标的不记更新时间：30 分钟后撤单


# ── r3.1 最后确认的意见 ───────────────────────────────────────────────────────────────

def test_unknown_fresh_fill_defers_instead_of_marking_mixed(monkeypatch, rsb, ex):
    mixed = []
    monkeypatch.setattr(cycle.trade_guard, "mark_mixed", lambda *a: mixed.append(a))
    answers = iter([0.3, None])                                         # 最终成交 0.3；复查时查不到
    monkeypatch.setattr(cycle, "_order_fill", lambda inst, oid: next(answers))
    _state({"long": dict(OL, placed=SUN - 600)})
    ex["orders"] = []
    ex["pos"] = [{"posSide": "long", "pos": 0.66, "margin": 25.0, "cTime": (SUN - 60) * 1000}]
    cycle.manage_range_orders(now=SUN)
    st = _st()
    assert not mixed and "long" in st["orders"] and not st["filled"] and "下一轮再认" in _log(rsb)


def test_withdraw_stops_placing_in_the_same_pass(monkeypatch, rsb, placer):
    cycle._save_range({INST: {"symbol": "SOXL", "inst": INST,
                              "orders": {"long": dict(OL, placed=900.0)}, "filled": {}}})

    def drop(inst, st, side, o, why, now):   # 改价撤单时发现混了手动单
        st["orders"].pop(side, None)
        st["withdraw"] = True
        return True
    monkeypatch.setattr(cycle, "_drop_range_order", drop)
    moved = _res()
    moved["plans"]["long"][0]["entry_price"] = 38.12
    state = cycle.register_range_setups([moved], now=1000.0)
    assert not placer["placed"] and INST not in state                     # 这一轮也不再挂新单


def test_unresolved_range_side_is_left_alone_this_round(monkeypatch, tmp_path):
    tg, _ = _guard(monkeypatch, tmp_path, {("swap", "fills"): [
        {"posSide": "long", "side": "buy", "tag": "CLI", "ts": "9000"}]})
    monkeypatch.setattr(tg, "BASE", tmp_path)
    p = {"posSide": "long", "cTime": 9000, "avgPx": 38.05}
    (tmp_path / "range_state.json").write_text(json.dumps({INST: {"orders": {"long": {"ord_id": "O1"}}, "filled": {}}}),
                                               encoding="utf-8")
    assert tg.position_owner(INST, p) == "unknown"                      # 区间单还没认领：这一轮不碰
    (tmp_path / "range_state.json").write_text(json.dumps({INST: {"orders": {}, "filled": {"long": {"cTime": 9000}}}}),
                                               encoding="utf-8")
    assert tg.position_owner(INST, p) == "system"                       # 认领了：按系统仓管


def test_reconcile_cancels_a_previous_positions_stop_left_on_a_new_manual_position(monkeypatch, tmp_path):
    # r3.6 审查修正：系统上一笔仓留下的止损（早于用户这笔手动仓开仓）挂在了用户新开的手动仓上：撤掉；用户自己的不碰
    algos = [{"algoId": "OLD", "posSide": "short", "slTriggerPx": "38.60", "sz": "3", "state": "live",
              "cTime": "1000", "tag": "CLI"},
             {"algoId": "USER", "posSide": "short", "slTriggerPx": "38.90", "sz": "50", "state": "live",
              "cTime": "1000", "tag": ""}]
    tg, calls = _guard(monkeypatch, tmp_path, {("account", "positions"): [MANUAL_SHORT],
                                               ("swap", "algo", "orders"): algos,
                                               ("swap", "orders"): [], ("swap", "fills"): MANUAL_FILLS})
    tg.reconcile_algos(INST, lambda m: None, 0.01)
    assert [c[c.index("--algoId") + 1] for c in calls if "--algoId" in c] == ["OLD"]
