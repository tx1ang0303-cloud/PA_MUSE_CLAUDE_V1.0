#!/usr/bin/env python3
"""Brooks 价格行为规则引擎（2026-11-29 r2.6 起；r2.7 加档位、提前单、均线确认）。

用户定“去掉 LLM，直接根据现有系统写策略”：把现有程序已经算好的规则书判断
（PA_Agent 的 decision_nodes / market_features / kline_features）按《交易二元决策树》的顺序
串成一个确定的决定。不调用模型；阈值全部沿用规则书和现有代码，不用历史数据调参。

决策顺序（括号里是规则书章节）：
  0. 闸门：数据不足（§1.1）、铁丝网（§6.4）、尖峰后反转风险（§3.5 路径 C）→ 观望
  1. 方向由 §2.4 Always In 定（只顺势，规则书“禁止逆势”）：AIL 只找多、AIS 只找空、无 → 观望。
     §2.3 近端（K8–K1）投票只要不反向；§2.4 强弱三档：强 / 近端弱 / 仅背景。
  1b. 均线确认（r2.7，按档位；用户的“多头排列 / 二次回踩 / 520”）：
     均衡：520 状态（MA5 在 MA20 上方做多、下方做空）；
     保守：多头排列（MA5 > MA10 > MA20 且 MA20 向上）+ Always In 强 + 回撤回到 20 线附近 + 盈亏比 ≥ 1.5；
     激进、极度激进：不加均线确认。均线来源：币用主周期（1H）K 线，股票用日线（调用方传 trend_ma）。
  2. 形态：顺势回撤里的下一次触发（多 H1/H2/H3，空 L1/L2/L3）。
     H1：激进/均衡要求 Always In 强且 §2.5 惯性强；极度激进只要求惯性强；保守不做 H1。
     K1 自己已经触发 → 入场已错过，不追；没有进行中的回撤 → 不追高；已触发 3 次以上不做。
  3. 信号棒：主周期 K1 是同向强信号棒（§9.2）且不过长（§9.3）→ 确认单；
     主周期信号棒不合格、但给了盯盘周期（15m）且其 K1 合格 → 提前单（保守档不做提前单）。
  4. 定价（§10）：入场 = 信号棒高点 + 1 跳（突破单；做空为低点 − 1 跳）；
     止损 = 主周期回撤段的极点外 1 跳（结构失效位），不足 0.3% 换更远的结构位，仍不足或超过 3% → 不做；
     TP1 = 主周期回撤起点的波段高点（测试前高；做空为前低），盈亏比低于档位下限 → 不做，> 2 → 封顶 2R；
     TP2 = 最近一段的等距目标，至少是 TP1 距离的 2 倍
  5. 胜率：Brooks 书里的经验值（1R 目标约 60%、2R 约 40%，中间线性），不拟合
  6. 交易者方程：胜率×(RR − 盈利成本) > 败率×(1 + 亏损成本)。突破单入场是吃单 0.05%，
     成本在 trade_metrics 的两侧成本（按挂单入场算）上各加 0.03%；再跑一遍 trade_metrics 的价位校验。
"""
from __future__ import annotations

import math
from typing import Any

MIN_STOP_PCT = 0.003            # 与 trade_metrics.MIN_STOP_DISTANCE_PCT、auto_trade_cycle.MIN_RISK_PCT 一致（测试检查）
MAX_STOP_PCT = 0.03             # 结构止损超过 3%：日内不做
MIN_RR, MAX_RR = 1.0, 2.0       # 规则书 §10：RR < 1 不做，> 2 封顶
CONSERVATIVE_MIN_RR = 1.5       # 保守档的盈亏比下限
P_AT_1R, P_AT_2R = 0.60, 0.40   # Brooks 经验值
STOP_ENTRY_EXTRA_COST = 0.0003  # 突破单入场吃单 0.05% − 挂单 0.02%
MAX_TRIGGERS = 3
EMA_TOUCH_ATR = 0.3             # 保守档“回撤回到 20 线附近”：回撤段最低点离 EMA20 不超过 0.3 个 ATR
RULE_CONFIDENCE = 60            # 兼容桥接的最低信心校验（规则单不按信心分仓位）
ENGINE_VERSION = "brooks-v2"
STANCES = ("保守", "均衡", "激进", "极度激进")
DEFAULT_STANCE = "激进"          # 不传档位时与 r2.6 的规则完全一样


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


def ma_state(closes_newest_first) -> dict | None:
    """MA5 / MA10 / MA20（简单均线，收盘价，新到旧排列）。不足 23 根返回 None。"""
    c = [float(x) for x in closes_newest_first if x is not None]
    if len(c) < 23:
        return None

    def sma(n, start=0):
        return sum(c[start:start + n]) / n
    ma5, ma10, ma20, ma20_prev = sma(5), sma(10), sma(20), sma(20, 3)
    return {"ma5": round(ma5, 8), "ma10": round(ma10, 8), "ma20": round(ma20, 8),
            "ma20_prev3": round(ma20_prev, 8),
            "above": ma5 > ma20, "below": ma5 < ma20,                       # 520 状态
            "align_bull": ma5 > ma10 > ma20 and ma20 > ma20_prev,          # 多头排列且 MA20 向上
            "align_bear": ma5 < ma10 < ma20 and ma20 < ma20_prev}


def _tick_of(frame: Any, tick: float | None) -> float:
    if tick and tick > 0:
        return float(tick)
    from pa_agent.util.price_tick import infer_price_tick_from_frame
    t = infer_price_tick_from_frame(frame)
    return float(t) if t else 0.0


def decide(frame: Any, tick: float | None = None, early_frame: Any = None,
           stance: str = DEFAULT_STANCE, trend_ma: dict | None = None) -> dict:
    """对主周期的已收盘 K 线快照（bars[0] = K1）给出决定：trade / wait / reject。
    early_frame：盯盘周期（币用 15m）快照，给了就允许提前单；trend_ma：均线确认的来源（股票传日线的
    ma_state，不传就用主周期自己的收盘价）。"""
    from pa_agent.ai.decision_nodes import (check_preflight_data, judge_always_in, judge_direction,
                                            judge_momentum_strength, judge_signal_bar_direction,
                                            judge_signal_bar_length)
    from pa_agent.ai.kline_features import compute_kline_geometry_features
    from pa_agent.ai.market_features import compute_simple_market_features

    if stance not in STANCES:
        stance = DEFAULT_STANCE
    checks: list = []

    def note(node: str, answer: str, text: str) -> None:
        checks.append({"node": node, "answer": answer, "note": text[:200]})

    def done(outcome: str, reason: str, **extra) -> dict:
        return {"engine": ENGINE_VERSION, "stance": stance, "outcome": outcome, "reason": reason,
                "checks": checks, "setup": extra.pop("setup", None), "plan": extra.pop("plan", None), **extra}

    pre = check_preflight_data(frame)
    if not pre.ok:
        note("1.1", "否", pre.reason)
        return done("wait", f"数据不足（§1.1）：{pre.reason}")
    bars = frame.bars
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

    # ── 1b. 均线确认（按档位）─────────────────────────────────────────────────
    if stance in ("均衡", "保守"):
        ma = trend_ma or ma_state([b.close for b in bars])
        if not ma:
            return done("wait", f"{stance}档：均线数据不足，无法确认方向")
        note("MA", "是", f"MA5 {ma['ma5']:.6g} / MA10 {ma['ma10']:.6g} / MA20 {ma['ma20']:.6g}")
        if (long and not ma["above"]) or (not long and not ma["below"]):
            return done("wait", f"{stance}档：520 状态不符（MA5 {ma['ma5']:.6g} {'≤' if long else '≥'} "
                                f"MA20 {ma['ma20']:.6g}），不做{'多' if long else '空'}")
        if stance == "保守":
            if not (ma["align_bull"] if long else ma["align_bear"]):
                return done("wait", f"保守档：不是{'多' if long else '空'}头排列（MA5、MA10、MA20 顺序或 MA20 方向不符）")
            if strength != "强":
                return done("wait", f"保守档：Always In 不够强（{strength}）")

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
    if nxt == 1:
        if stance == "保守":
            return done("wait", f"保守档不做 {tag}，等第二次入场")
        need_strong = stance != "极度激进"
        if (need_strong and strength != "强") or f25.answer != "是":
            return done("wait", f"{tag} 只在{'强 Always In 且' if need_strong else ''}惯性强时做"
                                f"（§2.4 {strength}、§2.5 {f25.answer}），等第二次入场")
    note("9.4", "是", f"下一次触发是 {tag}（回撤起点 K{leg_start}）")

    leg_bars = [b for b in bars if b.seq <= leg_start]
    if stance == "保守":   # 二次回踩要回到 20 线附近
        ema = tuple(getattr(frame.indicators, "ema20", ()) or ())
        atr = tuple(getattr(frame.indicators, "atr14", ()) or ())
        touched = False
        for b in leg_bars:
            i = b.seq - 1
            if i < len(ema) and i < len(atr) and ema[i] == ema[i] and atr[i] == atr[i]:
                if (long and b.low <= ema[i] + EMA_TOUCH_ATR * atr[i]) or \
                        (not long and b.high >= ema[i] - EMA_TOUCH_ATR * atr[i]):
                    touched = True
                    break
        if not touched:
            return done("wait", f"保守档：{'回撤' if long else '反弹'}没有回到 20 线附近，不做", setup=tag)
    min_rr = CONSERVATIVE_MIN_RR if stance == "保守" else MIN_RR
    origin = bars[leg_start - 1] if 0 < leg_start <= len(bars) else None

    def price(signal_bar, tier: str, signal_tf: str) -> dict:
        """§10 定价（止损、目标都按主周期结构），过交易者方程和 trade_metrics 校验。"""
        if long:
            entry = round_to_tick(signal_bar.high + tick, tick, up=True)
            cands = sorted({min(b.low for b in leg_bars) - tick}
                           | ({feats.invalidation_long - tick} if feats.invalidation_long else set())
                           | {s - tick for s in feats.supports}, reverse=True)
            target = origin.high if origin else None
        else:
            entry = round_to_tick(signal_bar.low - tick, tick, up=False)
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
        if rr < min_rr - 1e-9:
            return done("reject", f"到前{'高' if long else '低'}的盈亏比 {rr:.2f} 不足 {min_rr:g}（§10 空间不足）",
                        setup=tag)
        rr = min(rr, MAX_RR)
        tp1 = round_to_tick(entry + rr * risk if long else entry - rr * risk, tick, up=not long)
        rr = abs(tp1 - entry) / risk
        if rr < min_rr - 1e-9:   # 取整把盈亏比压到下限以下时，改为远离入场的方向取整
            tp1 = round_to_tick(entry + min_rr * risk if long else entry - min_rr * risk, tick, up=long)
            rr = abs(tp1 - entry) / risk
        mm = [m.target_price for m in feats.measured_moves if m.kind == ("leg_up" if long else "leg_down")]
        far = entry + 2 * (tp1 - entry)
        if mm:
            far = max(far, mm[0]) if long else min(far, mm[0])
        tp2 = round_to_tick(far, tick, up=long)
        p = win_prob(rr)
        e = equation(p, rr, stop_pct)
        cw, cl = _costs()
        plan = {"order_type": "突破单", "order_direction": "做多" if long else "做空",
                "entry_price": entry, "stop_loss_price": stop, "take_profit_price": tp1,
                "take_profit_price_2": tp2, "estimated_win_rate": round(p * 100),
                "trade_confidence": RULE_CONFIDENCE, "rr": round(rr, 3), "stop_pct": round(stop_pct, 5),
                "expectancy_r": round(e, 3), "tier": tier, "signal_tf": signal_tf, "stance": stance,
                # 周期触发后按现价重算期望要用（r2.6.1）：突破单吃单入场的两侧成本
                "cost_win_pct": round(cw, 6), "cost_loss_pct": round(cl, 6)}
        note("10.3", "是" if e > 0 else "否",
             f"{tier}单：胜率 {p:.0%}、RR {rr:.2f}、止损 {stop_pct:.2%}，扣成本后期望 {e:+.3f}R")
        if e <= 0:
            return done("reject", f"扣成本后期望 {e:+.3f}R 不为正（§10.3）", setup=tag, plan=plan)
        from pa_agent.util import trade_metrics as tm
        errs = [x for x in tm.validate_order_trade_metrics(dict(plan), apply_rr_cap_adjustment=False)
                if "trader equation" not in x]   # 方程已按突破单成本算过（更严）
        if errs:
            return done("reject", "价位校验不通过：" + "；".join(errs)[:300], setup=tag, plan=plan)
        return done("trade", f"{tag} {'做多' if long else '做空'}（{tier}单，{signal_tf} 信号棒）：突破单 {entry}，"
                             f"止损 {stop}，TP1 {tp1}（{rr:.2f}R）", setup=tag, plan=plan)

    side_cn = "做多" if long else "做空"
    geo = {f.seq: f for f in compute_kline_geometry_features(frame)}
    f92 = judge_signal_bar_direction(1, side_cn, geo)
    note("9.2", f92.answer, f92.reason)
    f93 = judge_signal_bar_length(1, geo) if f92.answer == "是" else None
    if f93 is not None:
        note("9.3", f93.answer, f93.reason)
    main_tf = getattr(frame, "timeframe", "") or "主周期"
    if f92.answer == "是" and f93.answer != "是":
        return price(bars[0], "确认", main_tf)
    main_why = (f"K1 不是合格的{'阳' if long else '阴'}线信号棒（§9.2）" if f92.answer != "是"
                else "信号棒过长（§9.3），止损太远")
    if early_frame is None or stance == "保守":
        return done("wait", f"{main_why}，等信号棒", setup=tag)

    # ── 提前单：主周期形态在进行中，盯盘周期（15m）出现同向强信号棒 ─────────────────────
    early_tf = getattr(early_frame, "timeframe", "") or "盯盘周期"
    egeo = {f.seq: f for f in compute_kline_geometry_features(early_frame)}
    e92 = judge_signal_bar_direction(1, side_cn, egeo)
    note("9.2E", e92.answer, f"{early_tf}：{e92.reason}")
    if e92.answer != "是":
        return done("wait", f"{main_why}；{early_tf} 也没有合格信号棒，等信号棒", setup=tag)
    e93 = judge_signal_bar_length(1, egeo)
    note("9.3E", e93.answer, f"{early_tf}：{e93.reason}")
    if e93.answer == "是":
        return done("wait", f"{main_why}；{early_tf} 信号棒过长", setup=tag)
    return price(early_frame.bars[0], "提前", early_tf)
