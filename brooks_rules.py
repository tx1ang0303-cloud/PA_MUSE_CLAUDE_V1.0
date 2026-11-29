#!/usr/bin/env python3
"""Brooks 价格行为规则引擎（2026-11-29 r2.6）。

用户定“去掉 LLM，直接根据现有系统写策略”：把现有程序已经算好的规则书判断
（PA_Agent 的 decision_nodes / market_features / kline_features）按《交易二元决策树》的顺序
串成一个确定的决定。不调用模型；阈值全部沿用规则书和现有代码，不用历史数据调参。

决策顺序（括号里是规则书章节）：
  0. 闸门：数据不足（§1.1）、铁丝网（§6.4）、尖峰后反转风险（§3.5 路径 C）→ 观望
  1. 方向由 §2.4 Always In 定（只顺势，规则书“禁止逆势”）：AIL 只找多、AIS 只找空、无 → 观望。
     §2.3 近端（K8–K1）投票只要不反向（AIL 时不是空头）：回撤中近端本来就偏弱或中性，
     反向说明回撤可能变成反转 → 观望。§2.4 的强弱分三档：近端结构确认（强）、
     近端确认但结构弱/回撤深、仅背景确认。
  2. 形态：顺势回撤里的下一次触发（多 H1/H2/H3，空 L1/L2/L3）。
     H1 只在强 Always In 且 §2.5 惯性强时做（强趋势里买 H1）；H2、H3（楔形旗）三档都做
     （仅背景确认时规则书说“优先等待……二次入场”，正是 H2/H3）；已触发 3 次以上不做。
     K1 自己已经触发 → 入场已错过，不追；没有进行中的回撤 → 不追高，等回撤。
  3. 信号棒 K1：§9.2 是同向强信号棒（趋势阳线做多 / 趋势阴线做空），§9.3 不过长
  4. 定价（§10）：入场 = K1 高点 + 1 跳（突破单，Brooks 的标准入场；做空为 K1 低点 − 1 跳）；
     止损 = 回撤段的极点外 1 跳（结构失效位），不足 0.3% 就换更远的结构位，仍不足或超过 3% → 不做；
     TP1 = 回撤起点的波段高点（测试前高；做空为前低），盈亏比 < 1 → 不做（空间不足），> 2 → 封顶 2R；
     TP2 = 最近一段的等距目标，至少是 TP1 距离的 2 倍
  5. 胜率：Brooks 书里的经验值（好的顺势回撤入场，1R 目标约 60%、2R 约 40%，中间线性），不拟合
  6. 交易者方程：胜率×(RR − 盈利成本) > 败率×(1 + 亏损成本)。突破单入场是吃单 0.05%，
     成本在 trade_metrics 的两侧成本（按挂单入场算）上各加 0.03%；再跑一遍 trade_metrics 的价位校验。
r2.6 只在影子模式运行：只记录本来会下的单，不下单。
"""
from __future__ import annotations

import math
from typing import Any

MIN_STOP_PCT = 0.003            # 与 trade_metrics.MIN_STOP_DISTANCE_PCT、auto_trade_cycle.MIN_RISK_PCT 一致（测试检查）
MAX_STOP_PCT = 0.03             # 结构止损超过 3%：日内不做
MIN_RR, MAX_RR = 1.0, 2.0       # 规则书 §10：RR < 1 不做，> 2 封顶
P_AT_1R, P_AT_2R = 0.60, 0.40   # Brooks 经验值
STOP_ENTRY_EXTRA_COST = 0.0003  # 突破单入场吃单 0.05% − 挂单 0.02%
MAX_TRIGGERS = 3
RULE_CONFIDENCE = 60            # 兼容桥接与 Tier 分档（规则单都按 Tier 1）
ENGINE_VERSION = "brooks-v1"


def round_to_tick(px: float, tick: float, up: bool) -> float:
    if not tick or tick <= 0:
        return px
    q = px / tick
    q = math.ceil(q - 1e-9) if up else math.floor(q + 1e-9)
    decimals = max(0, -int(math.floor(math.log10(tick)))) if tick < 1 else 0
    return round(q * tick, decimals)


def win_prob(rr: float) -> float:
    rr = max(MIN_RR, min(MAX_RR, rr))
    return P_AT_1R - (P_AT_1R - P_AT_2R) * (rr - MIN_RR) / (MAX_RR - MIN_RR)


def _costs(extra: float = STOP_ENTRY_EXTRA_COST):
    """(盈利出场成本, 亏损出场成本)，占入场价比例：trade_metrics 的两侧成本 + 突破单吃单入场的差额。"""
    from pa_agent.util.trade_metrics import COST_LOSS_PCT, COST_WIN_PCT
    return COST_WIN_PCT + extra, COST_LOSS_PCT + extra


def expectancy_r(p: float, rr: float, stop_pct: float, cost_win_pct: float, cost_loss_pct: float) -> float:
    """扣盈亏两侧成本后的期望（单位 R）；纯计算，不导入 PA_Agent（周期进程里也能用）。"""
    return p * (rr - cost_win_pct / stop_pct) - (1.0 - p) * (1.0 + cost_loss_pct / stop_pct)


def equation(p: float, rr: float, stop_pct: float, extra: float = STOP_ENTRY_EXTRA_COST):
    """扣盈亏两侧成本后的期望（单位 R）。"""
    cw, cl = _costs(extra)
    return expectancy_r(p, rr, stop_pct, cw, cl)


def _tick_of(frame: Any, tick: float | None) -> float:
    if tick and tick > 0:
        return float(tick)
    from pa_agent.util.price_tick import infer_price_tick_from_frame
    t = infer_price_tick_from_frame(frame)
    return float(t) if t else 0.0


def decide(frame: Any, tick: float | None = None) -> dict:
    """对一个已收盘 K 线快照（bars[0] = K1）给出决定：trade / wait / reject。"""
    from pa_agent.ai.decision_nodes import (check_preflight_data, judge_always_in, judge_direction,
                                            judge_momentum_strength, judge_signal_bar_direction,
                                            judge_signal_bar_length)
    from pa_agent.ai.kline_features import compute_kline_geometry_features
    from pa_agent.ai.market_features import compute_simple_market_features

    checks: list = []

    def note(node: str, answer: str, text: str) -> None:
        checks.append({"node": node, "answer": answer, "note": text[:200]})

    def done(outcome: str, reason: str, **extra) -> dict:
        return {"engine": ENGINE_VERSION, "outcome": outcome, "reason": reason, "checks": checks,
                "setup": extra.pop("setup", None), "plan": extra.pop("plan", None), **extra}

    pre = check_preflight_data(frame)
    if not pre.ok:
        note("1.1", "否", pre.reason)
        return done("wait", f"数据不足（§1.1）：{pre.reason}")
    bars = frame.bars
    k1 = bars[0]
    tick = _tick_of(frame, tick)
    feats = compute_simple_market_features(frame)
    if feats.barbwire_candidate:
        note("6.4", "是", f"铁丝网评分 {feats.barbwire_score:.2f}")
        return done("wait", "铁丝网（§6.4），观望")
    if feats.spike_aftermath_hint in ("origin_break_risk", "sticky_reversal_risk"):
        note("3.5", "是", feats.spike_aftermath_hint)
        return done("wait", f"尖峰后有反转风险（§3.5 路径 C：{feats.spike_aftermath_hint}），观望")

    direction, f23 = judge_direction(frame)
    note("2.3", f23.answer, direction)
    f24 = judge_always_in(frame)
    rs = f24.reason or ""
    strength = ("强" if ("强AIL" in rs or "强AIS" in rs)
                else "仅背景" if "仅背景确认" in rs else "近端弱")
    note("2.4", f24.answer, f"{f24.branch}（{strength}）" if f24.branch else "无")
    f25 = judge_momentum_strength(frame, direction=direction)
    note("2.5", f25.answer, f25.branch or "")
    if f24.branch == "AIL" and direction != "bearish":
        long = True
    elif f24.branch == "AIS" and direction != "bullish":
        long = False
    elif f24.branch in ("AIL", "AIS"):
        return done("wait", f"§2.4 {f24.branch}，但 §2.3 近端已转为 {direction}：回撤可能变成反转，观望")
    else:
        return done("wait", f"不在 Always In 状态（§2.4 无，§2.3 {direction}）：只顺势，观望")

    hl = feats.hl_count
    count = hl.bull_count if long else hl.bear_count
    last = hl.last_bull_trigger_seq if long else hl.last_bear_trigger_seq
    leg_start = hl.bull_leg_start_seq if long else hl.bear_leg_start_seq
    letter = "H" if long else "L"
    if leg_start is None:
        return done("wait", f"不在{'回撤' if long else '反弹'}中（没有进行中的{'回撤' if long else '反弹'}段），不追，等{'回撤' if long else '反弹'}")
    if last == 1:
        return done("wait", f"{letter}{count} 已在 K1 触发，入场已错过，不追")
    nxt = count + 1
    tag = f"{letter}{nxt}"
    if nxt > MAX_TRIGGERS:
        return done("wait", f"{'回撤' if long else '反弹'}里已触发 {count} 次，趋势可能转弱，观望")
    if nxt == 1 and (strength != "强" or f25.answer != "是"):
        return done("wait", f"{tag} 只在强 Always In 且惯性强时做（§2.4 {strength}、§2.5 {f25.answer}），"
                            "等第二次入场")
    note("9.4", "是", f"下一次触发是 {tag}（回撤起点 K{leg_start}）")

    geo = {f.seq: f for f in compute_kline_geometry_features(frame)}
    f92 = judge_signal_bar_direction(1, "做多" if long else "做空", geo)
    note("9.2", f92.answer, f92.reason)
    if f92.answer != "是":
        return done("wait", f"K1 不是合格的{'阳' if long else '阴'}线信号棒（§9.2），等信号棒", setup=tag)
    f93 = judge_signal_bar_length(1, geo)
    note("9.3", f93.answer, f93.reason)
    if f93.answer == "是":
        return done("wait", "信号棒过长（§9.3），止损太远，放弃", setup=tag)

    # ── 定价（§10）──────────────────────────────────────────────────────────
    leg_bars = [b for b in bars if b.seq <= leg_start]
    origin = bars[leg_start - 1] if 0 < leg_start <= len(bars) else None
    if long:
        entry = round_to_tick(k1.high + tick, tick, up=True)
        cands = sorted({min(b.low for b in leg_bars) - tick}
                       | ({feats.invalidation_long - tick} if feats.invalidation_long else set())
                       | {s - tick for s in feats.supports}, reverse=True)
        target = origin.high if origin else None
    else:
        entry = round_to_tick(k1.low - tick, tick, up=False)
        cands = sorted({max(b.high for b in leg_bars) + tick}
                       | ({feats.invalidation_short + tick} if feats.invalidation_short else set())
                       | {r + tick for r in feats.resistances})
        target = origin.low if origin else None
    stop = None
    for c in cands:   # 由近到远，取第一个够 0.3% 的结构位
        dist = (entry - c) if long else (c - entry)
        if dist > 0 and dist / entry >= MIN_STOP_PCT - 1e-12:
            stop = round_to_tick(c, tick, up=not long)
            break
    if stop is None:
        return done("reject", f"结构止损不足入场价的 {MIN_STOP_PCT:.1%}，更远处也没有结构位（§10）", setup=tag)
    risk = abs(entry - stop)
    stop_pct = risk / entry
    if stop_pct > MAX_STOP_PCT:
        return done("reject", f"结构止损 {stop_pct:.2%} 超过 {MAX_STOP_PCT:.0%}，日内不做", setup=tag)
    if target is None or ((target - entry) if long else (entry - target)) <= 0:
        return done("reject", "回撤起点的前高/前低已在入场价另一侧，没有目标空间", setup=tag)
    rr = abs(target - entry) / risk
    if rr < MIN_RR - 1e-9:
        return done("reject", f"到前{'高' if long else '低'}的盈亏比 {rr:.2f} 不足 1（§10 空间不足）", setup=tag)
    rr = min(rr, MAX_RR)
    tp1 = round_to_tick(entry + rr * risk if long else entry - rr * risk, tick, up=not long)
    rr = abs(tp1 - entry) / risk
    if rr < MIN_RR - 1e-9:   # 取整把盈亏比压到 1 以下时，改为远离入场的方向取整
        tp1 = round_to_tick(entry + MIN_RR * risk if long else entry - MIN_RR * risk, tick, up=long)
        rr = abs(tp1 - entry) / risk
    mm = [m.target_price for m in feats.measured_moves if m.kind == ("leg_up" if long else "leg_down")]
    far = entry + 2 * (tp1 - entry)
    if mm:
        far = max(far, mm[0]) if long else min(far, mm[0])
    tp2 = round_to_tick(far, tick, up=long)
    p = win_prob(rr)
    e = equation(p, rr, stop_pct)
    plan = {"order_type": "突破单", "order_direction": "做多" if long else "做空",
            "entry_price": entry, "stop_loss_price": stop, "take_profit_price": tp1,
            "take_profit_price_2": tp2, "estimated_win_rate": round(p * 100),
            "trade_confidence": RULE_CONFIDENCE, "rr": round(rr, 3), "stop_pct": round(stop_pct, 5),
            "expectancy_r": round(e, 3),
            # 周期触发后按现价重算期望要用（r2.6.1）：突破单吃单入场的两侧成本
            "cost_win_pct": round(_costs()[0], 6), "cost_loss_pct": round(_costs()[1], 6)}
    note("10.3", "是" if e > 0 else "否", f"胜率 {p:.0%}、RR {rr:.2f}、止损 {stop_pct:.2%}，扣成本后期望 {e:+.3f}R")
    if e <= 0:
        return done("reject", f"扣成本后期望 {e:+.3f}R 不为正（§10.3）", setup=tag, plan=plan)

    from pa_agent.util import trade_metrics as tm
    errs = [x for x in tm.validate_order_trade_metrics(dict(plan), apply_rr_cap_adjustment=False)
            if "trader equation" not in x]   # 方程已按突破单成本算过（更严）
    if errs:
        return done("reject", "价位校验不通过：" + "；".join(errs)[:300], setup=tag, plan=plan)
    return done("trade", f"{tag} {'做多' if long else '做空'}：突破单 {entry}，止损 {stop}，TP1 {tp1}（{rr:.2f}R）",
                setup=tag, plan=plan)
