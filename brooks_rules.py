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
import os
from typing import Any

FIRST_ENTRY_STRENGTH_MODE = os.environ.get("PA_FIRST_ENTRY_STRENGTH_MODE", "structural")

MACRO_MIN_STOP_PCT = 0.01       # macro_trend_3r：最小结构止损距离 1.0%（压低手续费占 R 比例至 <10%）
MACRO_MAX_STOP_PCT = 0.02       # macro_trend_3r（r6.2）：结构止损上限 2.0%（3年IS+OOS实证 >2% 宽止损衰竭单净亏）
MACRO_MAX_TRIGGERS = 3          # macro_trend_3r（r6.2）：最多做到 H3/L3，剔除 H4/L4、H5/L5 末端衰竭回撤
MACRO_TP1_RR = 2.0              # macro_trend_3r（r6.2）：不推保本双止盈第一档 50% @ 2.0R（Maker 限价）
MACRO_TARGET_RR = 3.0           # macro_trend_3r（r6.2）：不推保本双止盈第二档 50% @ 3.0R（保留原结构止损不推保本）
MACRO_ASSUMED_WIN_RATE = 0.39   # r6.2：双止盈 50%@2R+50%@3R 口径下 3 年实证胜率约 39%~43%（IS 39.2% / OOS 42.2%）
DEFAULT_ENTRY_PROFILE = "macro_trend_3r"   # r5.0 默认启用正期望宏观顺势 3R 组合（设 PA_ENTRY_PROFILE=legacy 回 r4.0.1）


def macro_trend_3r_profile_enabled() -> bool:
    return os.getenv("PA_ENTRY_PROFILE", DEFAULT_ENTRY_PROFILE).strip().lower() == "macro_trend_3r"

MIN_STOP_PCT = 0.003            # 与 trade_metrics.MIN_STOP_DISTANCE_PCT、auto_trade_cycle.MIN_RISK_PCT 一致（测试检查）
MAX_STOP_PCT = 0.03             # 结构止损超过 3%：日内不做
MIN_RR, MAX_RR = 1.0, 2.0       # 规则书 §10：RR < 1 不做，> 2 封顶
CONSERVATIVE_MIN_RR = 1.5       # 保守档的盈亏比下限
P_AT_1R, P_AT_2R = 0.60, 0.40   # Brooks 经验值
STOP_ENTRY_EXTRA_COST = 0.0003  # 突破单入场吃单 0.05% − 挂单 0.02%
MAX_TRIGGERS = 5             # r3.28（用户 2026-12-02「做好3.28」）：3→5。回撤里已触发几次就判"趋势可能转弱"停手。
#                              趋势闸回测(审查/trend_gate_sweep.py，25 符号×8.5 天)：币-顺势 3→5 总R +2.65→+46.7、胜率
#                              36%→44%、信号还更多(165→212)——强趋势"磨着往上"(SOXL 类)时第 4/5 次回撤触发反而更好，
#                              卡在 3 把趋势续段漏了。留 5 不设"不限"(不限 +51.6 只多一点)，保一道趋势衰竭/瀑布安全阀。
#                              仅改此一条；闸4 量比小正(币 0.7)、闸6 RR 不清晰、闸1/2/3(不在回撤/K1 定义/已触发)代码级待后续。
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


def rule_market_quote_rejection(is_long, entry, stop, tp1, quote, max_chase_r, *,
                                cost_win_pct=None, cost_loss_pct=None, min_stop_pct=MIN_STOP_PCT,
                                entry_profile=None):
    """Check a polled trend entry at the observed price; None means it may proceed."""
    try:
        entry, stop, tp1, quote, max_chase_r, min_stop_pct = map(
            float, (entry, stop, tp1, quote, max_chase_r, min_stop_pct))
        cw = 0.0008 if cost_win_pct is None else float(cost_win_pct)
        cl = 0.0012 if cost_loss_pct is None else float(cost_loss_pct)
    except (TypeError, ValueError, OverflowError):
        return "报价、计划价或成本缺失，不追"
    if (not all(math.isfinite(x) for x in (entry, stop, tp1, quote, max_chase_r, min_stop_pct, cw, cl))
            or min(entry, stop, tp1, quote) <= 0 or min(max_chase_r, min_stop_pct, cw, cl) < 0):
        return "报价、计划价或成本无效，不追"
    sign = 1 if is_long else -1
    plan_risk = sign * (entry - stop)
    risk = sign * (quote - stop)
    reward = sign * (tp1 - quote)
    if min(plan_risk, risk, reward, sign * (tp1 - entry)) <= 0:
        return f"现价 {quote} 或计划价位已越过止损/止盈，形态失效，不追"
    if sign * (quote - entry) > max_chase_r * plan_risk + math.ulp(quote):
        return f"现价 {quote} 离入场价超过 {max_chase_r:g} 倍风险，不追"
    rr = reward / risk
    if rr < MIN_RR - 1e-9:
        return f"按现价 {quote} 重算盈亏比 {rr:.2f} 不足 {MIN_RR:g}，不追"
    stop_pct = risk / quote
    macro = entry_profile == "macro_trend_3r"
    max_stop_pct = MACRO_MAX_STOP_PCT if macro else MAX_STOP_PCT
    if macro:
        min_stop_pct = max(min_stop_pct, MACRO_MIN_STOP_PCT)
    if stop_pct < min_stop_pct - 1e-9:
        return f"现价 {quote} 距止损不足 {min_stop_pct:.2%}，不追"
    if stop_pct > max_stop_pct + 1e-9:
        return f"现价 {quote} 距止损超过 {max_stop_pct:.2%}，不追"
    probability = MACRO_ASSUMED_WIN_RATE if macro else win_prob(rr)
    ev = expectancy_r(probability, rr, stop_pct, cw, cl)
    if ev <= 0 or not math.isfinite(ev):
        return f"按现价 {quote} 重算扣成本期望 {ev:+.3f}R 不为正，不追"
    return None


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


# ── 分段止损 / 止盈（r3.2）────────────────────────────────────────────────────────────────────────
# 用户 2026-11-30：“止损还是分三段吧”“保留三段碰价就平，但是这三段应该是根据实际情况动态的”“止盈也是分段的吧，
# 保证盈利最大化和安全性”。止损三段各三分之一（交易所条件单，碰价就平）：第三段就是结构止损；前两段在入场价和
# 结构止损之间，离入场价至少 STAGE_NOISE_ATR 个 ATR（平常插针的范围以外），默认在止损距离的一半和第一段到结构止损
# 的中间，附近（STAGE_SNAP_ATR 个 ATR 内）有结构位（支撑 / 阻力、波段点）就挪到结构位外一跳；止损距离相对波动太窄
# 放不下就少段（两段，或只有结构止损）。止盈三段各三分之一：TP1 最近的结构目标，TP2 再远一档，TP3 留给行情延续；
# TP1 成交后止损移到保本价、TP2 成交后止损移到 TP1（防护 trade_guard.protect_profits 负责）。阈值是定性规则的保守
# 落地，不用历史数据调参。
STAGE_NOISE_ATR = 1.0     # 前两段止损离入场价至少 1 个 ATR
STAGE_GAP_ATR = 0.25      # 相邻两段（含结构止损）至少隔 0.25 个 ATR，否则少一段
STAGE_SNAP_ATR = 0.25     # 默认位置 0.25 个 ATR 以内有结构位，就挪到结构位外一跳
STAGE_FIRST_FRAC = 0.5    # 第一段至少在止损距离的一半处（再近就太容易被扫）
RANGE_TP2_FRAC = 0.75     # 区间单 TP2：走到对面挂单价的四分之三
# r3.5 试仓档（用户 2026-11-30“现在门槛会过严吗，有允许小幅度试仓吗”“做成3.5”）：均衡档里只差 520 均线方向（股票是日线 520）
# 或 H1 要求的强趋势加强惯性这两条档位层面的过滤时，不再观望，按“试仓”做（周期按八分之一仓）。Always In、信号棒（§9）、
# 结构止损 0.3%–3%、盈亏比 >= 1、扣成本期望为正（交易者方程）一条不松。记录里 Tier 为“币-试仓”等，单独统计。
# r4.0（用户 2026-12-02“在 3.28 基础上去掉试仓”）：试仓档关闭——不够强的 H1/H2 不再小仓试，改为观望等确认。
# 依据：回测试仓期望 -0.28R/信号（90d 15m），10d -0.67R；2026-12-02 早上 ZEC/NEAR 两单试仓 1 小时内双双止损 -9.17。
# 已开的试仓单（ARB/ENA）不受影响，继续按原有止损/止盈/防护管理到平仓；开关只拦新开单。
TRIAL_ENABLED = False
TRIAL_MIN_VOLUME_RATIO = 1.0   # 试仓的信号棒成交量不低于前 20 根的中位数（用户“其实还是要看k线和成交量”；1.0 只挡掉量偏弱的一半）
RANGE_STAGE_EDGE_GAP = 0.10   # 区间单前两段止损至少在边缘外 10% 区间高度（r3.2 审查修正：边缘外一两跳正是假突破刺出去的地方）
# r3.6 区间转趋势（用户 2026-11-30“所以走区间的票有可能变成趋势”“其实还是要看k线和成交量”“3.6做好后审查发布”）：
# K1 是强推 = 实体至少占整根的 RANGE_RUNNER_BODY_FRAC、收在最外侧四分之一、成交量 >= 前 20 根中位数的 RANGE_PUSH_VOLUME_RATIO 倍。
# 区间仓顺着强推时 TP3 挪到边缘外 RANGE_RUNNER_MM 个区间高度（等距目标），真突破后止损挪到突破点往回 RANGE_RUNNER_STOP_FRAC 个高度。
RANGE_RUNNER_BODY_FRAC = 0.6
RANGE_RUNNER_MM = 1.0
RANGE_RUNNER_STOP_FRAC = 0.1
RANGE_RUNNER_EDGE_FRAC = 0.25  # r3.6 审查修正：强推要收在对面边缘往里四分之一区间高度以内（或已在区间外）才放开
# r3.18（用户 2026-12-01“放开跑”）：强趋势顺势单（§2.4 强 AIL + 放量、非试仓）末段 1/3 不设固定 TP3，改由防护按峰值回撤
# RUNNER_TRAIL_ATR（trade_guard）个 ATR 跟踪——放开 2R 封顶、让大趋势多吃。放量门槛 = 信号棒量 >= 前 N 根中位数的该倍数。
RUNNER_MIN_VOLUME_RATIO = 1.2
# r3.22（用户 2026-12-01“非强趋势单做突破回踩”，选方案 A / 回踩信号棒 1/3）：非强趋势的确认 / 提前突破单，入场价从
# 「信号棒极值 ± 1 跳」改成「突破后回踩到信号棒内 PULLBACK_ENTRY_FRAC 深度」——吃更好的价、止损更近、没回踩就不成交
# （避免追高）。强趋势单（is_runner：§2.4 强 AIL + 放量）不回踩，照旧在突破点追（r3.18 让它吃大行情，等回踩会踏空）。
PULLBACK_ENTRY_FRAC = 0.33   # 约信号棒 1/3（用小数字面量，参数锁的 ast.literal_eval 读得了；取整后差别可忽略）
BREAKOUT_MIN_VOLUME_RATIO = 1.0   # P0-1（r3.24 审计）：非试仓确认/提前突破单的信号棒量比下限；量比低于此的弱突破不追（breakout_quality 一并把关 failed/wick_probe）


def stop_stages(long: bool, entry: float, stop: float, atr, structure=(), tick: float = 0.0,
                min_d: float = 0.0) -> list:
    """前两段止损的价位（不含结构止损），离入场价近的在前；放不下时少于两个（可能为空）。
    structure：入场价和止损之间可能的结构位（做多给支撑 / 波段低点，做空给阻力 / 波段高点），止损放在它外面一跳。
    min_d：离入场价的最小距离（区间单用来让前两段离开边缘）。前两段离入场价至少 1 个 ATR、不小于最小止损距离
    MIN_STOP_PCT，第一段至少在止损距离一半处（r3.2 审查修正：挪到结构位以后也一样）。"""
    try:
        entry, stop = float(entry), float(stop)
    except (TypeError, ValueError):
        return []
    r = (entry - stop) if long else (stop - entry)
    if not entry or r <= 0:
        return []
    a = float(atr) if atr and atr == atr and atr > 0 else r / 3.0
    nf, gap, snap = STAGE_NOISE_ATR * a, STAGE_GAP_ATR * a, STAGE_SNAP_ATR * a
    lo_d, hi_d = max(nf, float(min_d or 0), MIN_STOP_PCT * entry), r - gap
    lo1 = max(lo_d, STAGE_FIRST_FRAC * r)   # 第一段的下限
    if hi_d < lo1:
        return []   # 止损距离相对波动太窄：只有结构止损一段
    levels = []
    for s in structure or ():
        try:
            s = float(s)
        except (TypeError, ValueError):
            continue
        if s != s:
            continue
        d = (entry - (s - tick)) if long else ((s + tick) - entry)
        if lo_d <= d <= hi_d:
            levels.append(d)

    def snapped(d, floor):
        near = [x for x in levels if abs(x - d) <= snap and x >= floor - 1e-12]
        return min(near, key=lambda x: abs(x - d)) if near else d
    d1 = min(max(snapped(lo1, lo1), lo1), hi_d)
    ds = [d1]
    target = (d1 + r) / 2
    if target - d1 >= gap - 1e-12 and r - target >= gap - 1e-12:
        d2 = snapped(target, d1 + gap)
        if d2 - d1 >= gap - 1e-12 and r - d2 >= gap - 1e-12:
            ds.append(d2)
    out = []
    for d in ds:
        raw = entry - d if long else entry + d
        px = round_to_tick(raw, tick, up=not long) if tick else round(raw, 10)   # 往离入场价远的方向取整
        if ((stop < px < entry) if long else (entry < px < stop)) and (not out or abs(px - out[-1]) > 1e-12):
            out.append(px)
    return out


def tp_ladder(long: bool, entry: float, tps, tick: float = 0.0) -> list:
    """止盈价位按离入场价由近到远排好，去掉不在入场价外侧的、和前一个重复的（最多三个）。"""
    out = []
    for t in tps:
        try:
            t = float(t)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t) or t <= 0:   # r3.2 审查修正：NaN / 非正价格不进止盈
            continue
        if (t <= entry) if long else (t >= entry):
            continue
        if out and ((t <= out[-1]) if long else (t >= out[-1])):
            continue
        out.append(t)
    return out[:3]


def _tick_of(frame: Any, tick: float | None) -> float:
    if tick and tick > 0:
        return float(tick)
    from pa_agent.util.price_tick import infer_price_tick_from_frame
    t = infer_price_tick_from_frame(frame)
    return float(t) if t else 0.0


def decide(frame: Any, tick: float | None = None, early_frame: Any = None,
           stance: str = DEFAULT_STANCE, trend_ma: dict | None = None, *,
           htf_4h_ma: dict | None = None, htf_1d_ma: dict | None = None,
           _macro_probe: bool = False) -> dict:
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

    ctx: dict = {}

    def done(outcome: str, reason: str, **extra) -> dict:
        result = {"engine": ENGINE_VERSION, "stance": stance, "outcome": outcome, "reason": reason,
                  "checks": checks, "setup": extra.pop("setup", None), "plan": extra.pop("plan", None),
                  "volume": ctx.get("volume"), **extra}
        if "macro_context" in ctx:
            result["macro_context"] = ctx["macro_context"]
        if _macro_probe:
            # Never return an executable plan from the observation path, even
            # if the original downstream rules would otherwise emit trade.
            plan = result["plan"] if outcome == "trade" else None
            keys = ("order_direction", "entry_price", "stop_loss_price",
                    "take_profit_price", "signal_tf", "tier")
            return {"outcome": "observe", "plan": None, "research_only": True,
                    "probe": {"status": "evaluated", "downstream_outcome": outcome,
                              "setup": result["setup"], "reason": reason,
                              "reference": {k: plan.get(k) for k in keys} if plan else None}}
        return result

    pre = check_preflight_data(frame)
    if not pre.ok:
        note("1.1", "否", pre.reason)
        return done("wait", f"数据不足（§1.1）：{pre.reason}")
    bars = frame.bars
    ctx["volume"] = volume_state(bars)   # r3.1：只记录，供以后看成交量有没有用
    tick = _tick_of(frame, tick)
    feats = compute_simple_market_features(frame)
    if feats.barbwire_candidate:
        note("6.4", "是", f"铁丝网评分 {feats.barbwire_score:.2f}")
        return done("wait", "铁丝网（§6.4），观望")
    if feats.spike_aftermath_hint in ("origin_break_risk", "sticky_reversal_risk"):
        note("3.5", "是", feats.spike_aftermath_hint)
        return done("wait", f"尖峰后有反转风险（§3.5 路径 C：{feats.spike_aftermath_hint}），观望")

    macro_3r = macro_trend_3r_profile_enabled()
    direction, f23 = judge_direction(frame)
    note("2.3", f23.answer, direction)
    f24 = judge_always_in(frame, strength_mode=FIRST_ENTRY_STRENGTH_MODE) if macro_3r else judge_always_in(frame)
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

    trial: list = []   # r3.5：这一单靠试仓档放宽了哪几条
    # ── 1a'. 宏观多周期顺势共振闸门（macro_trend_3r：4H 均线多空排列 + 日线 520 同向）──────────
    if macro_3r:
        eff_4h_ma = htf_4h_ma
        if eff_4h_ma is None and str(getattr(frame, "timeframe", "")).lower() == "4h":
            eff_4h_ma = ma_state([b.close for b in bars])
        ok_4h = bool(eff_4h_ma and (eff_4h_ma.get("align_bull") if long else eff_4h_ma.get("align_bear")))
        ok_1d = bool(htf_1d_ma and (htf_1d_ma.get("above") if long else htf_1d_ma.get("below")))
        def context(ma, key, aligned):
            available = isinstance(ma, dict) and type(ma.get(key)) is bool
            return {"available": available, "aligned": aligned if available else None}
        ctx["macro_context"] = {
            "side": "long" if long else "short",
            "4h": context(eff_4h_ma, "align_bull" if long else "align_bear", ok_4h),
            "1d": context(htf_1d_ma, "above" if long else "below", ok_1d),
        }
        note("HTF", "是" if (ok_4h and ok_1d) else "否", f"4H排列={ok_4h} 日线520={ok_1d}")
        if not (ok_4h and ok_1d) and not _macro_probe:
            return done("wait", f"macro_trend_3r：4H 均线排列（{ok_4h}）或日线 520（{ok_1d}）未同向共振，观望")
    # ── 1b. 均线确认（按档位）─────────────────────────────────────────────────
    if stance in ("均衡", "保守"):
        ma = trend_ma or ma_state([b.close for b in bars])
        if not ma:
            return done("wait", f"{stance}档：均线数据不足，无法确认方向")
        note("MA", "是", f"MA5 {ma['ma5']:.6g} / MA10 {ma['ma10']:.6g} / MA20 {ma['ma20']:.6g}")
        if (long and not ma["above"]) or (not long and not ma["below"]):
            msg = (f"{stance}档：520 状态不符（MA5 {ma['ma5']:.6g} {'≤' if long else '≥'} "
                   f"MA20 {ma['ma20']:.6g}），不做{'多' if long else '空'}")
            if stance != "均衡" or not TRIAL_ENABLED:
                return done("wait", msg)
            trial.append("520 均线方向不符")
            note("TRIAL", "是", msg + "——试仓档放行")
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
    max_trig = MACRO_MAX_TRIGGERS if macro_3r else MAX_TRIGGERS
    if nxt > max_trig:
        return done("wait", f"{'回撤' if long else '反弹'}里已触发 {count} 次，趋势可能转弱，观望")
    if nxt == 1:
        if stance == "保守":
            return done("wait", f"保守档不做 {tag}，等第二次入场")
        need_strong = stance != "极度激进"
        first_strength = strength
        if stance == "均衡" and FIRST_ENTRY_STRENGTH_MODE != "legacy":
            first_ai = f24 if macro_3r else judge_always_in(frame, strength_mode=FIRST_ENTRY_STRENGTH_MODE)
            confirmed = first_ai.branch == f24.branch and f"强{f24.branch}" in (first_ai.reason or "")
            first_strength = "强" if confirmed else "未确认"
            note("2.4.H1L1", "是" if confirmed else "否", f"{tag} 结构强度：{first_strength}")
        if (need_strong and first_strength != "强") or f25.answer != "是":
            msg = (f"{tag} 只在{'强 Always In 且' if need_strong else ''}惯性强时做"
                   f"（§2.4 {first_strength}、§2.5 {f25.answer}），等第二次入场")
            if stance != "均衡" or not TRIAL_ENABLED:
                return done("wait", msg)
            trial.append(f"{tag} 趋势不够强（§2.4 {first_strength}、§2.5 {f25.answer}）")
            note("TRIAL", "是", msg + "——试仓档放行")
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

    def price(signal_bar, tier: str, signal_tf: str, vbars=None) -> dict:
        """§10 定价（止损、目标都按主周期结构），过交易者方程和 trade_metrics 校验。"""
        vr = (ctx["volume"] if not vbars or vbars is bars else volume_state(vbars)).get("ratio")
        if trial:
            # r3.5：放宽过档位过滤的单要看成交量——信号棒的量不低于前 20 根的中位数；量查不到也不试
            if vr is None or vr < TRIAL_MIN_VOLUME_RATIO:
                return done("wait", f"试仓要信号棒的成交量不低于前 20 根的中位数（量比 "
                                    f"{'—' if vr is None else f'{vr:.2f}'}），等放量（{'；'.join(trial)}）", setup=tag)
            tier = "试仓"   # 放宽过档位过滤的单一律按试仓做（仓位最小）
        # r3.18 强趋势末段跟踪用 is_runner（§2.4 强 AIL + 放量、非试仓）；r3.22 回踩入场用 pullback。
        is_runner = bool(not macro_3r and strength == "强" and not trial and vr is not None and vr >= RUNNER_MIN_VOLUME_RATIO)
        # r3.22（用户“非强趋势单做突破回踩”）：只有均衡档的二次入场投机单回踩进（追高最吃亏的那批）；强趋势（is_runner）
        # 在突破点追（r3.18 让它吃大行情、等回踩会踏空），保守档本就是最严格的趋势确认单、也直接追（不削弱它）。
        pullback = False if macro_3r else bool(stance == "均衡" and not is_runner and not trial)
        # P0-1（r3.24 审计 → r3.24.1 回测收敛）：非试仓突破单加"量闸"——信号棒量比低于下限不追（ZEC 量比 0.25 这类
        # 低量弱突破照样挡，有据、低误杀）。r3.24 原本还有 breakout_quality=failed/wick_probe 闸，但核心池 A/B 回测
        # 显示它把本该盈利的突破误杀（约 -21R/周）——breakout_quality 是"最近那次突破站没站稳"的过去式环境标签、不是
        # 本单的入场预测，故 r3.24.1 去掉该闸、只留量闸。追弱突破的残余由 r3.22 回踩入场 + 前向 per-setup 数据继续兜。
        if not trial and vr is not None and vr < BREAKOUT_MIN_VOLUME_RATIO:
            return done("wait", f"突破信号棒量比 {vr:.2f} < {BREAKOUT_MIN_VOLUME_RATIO:g}，量不足不追", setup=tag)
        sb_h, sb_l, sb_c = float(signal_bar.high), float(signal_bar.low), float(signal_bar.close)
        if long:
            brk = sb_h + tick
            pb = brk - PULLBACK_ENTRY_FRAC * (sb_h - sb_l)
            use_pb = pullback and sb_c > pb   # P2-4（r3.24）：收盘在回踩位上方才有真回撤空间，否则退回突破点（强阳棒不假装回踩）
            entry = round_to_tick(pb if use_pb else brk, tick, up=not use_pb)
            cands = sorted({min(b.low for b in leg_bars) - tick}
                           | ({feats.invalidation_long - tick} if feats.invalidation_long else set())
                           | {s - tick for s in feats.supports}, reverse=True)
            target = origin.high if origin else None
        else:
            brk = sb_l - tick
            pb = brk + PULLBACK_ENTRY_FRAC * (sb_h - sb_l)
            use_pb = pullback and sb_c < pb
            entry = round_to_tick(pb if use_pb else brk, tick, up=use_pb)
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
        if macro_3r and stop_pct < MACRO_MIN_STOP_PCT - 1e-12:
            return done("reject", f"macro_trend_3r：结构止损 {stop_pct:.2%} 不足 {MACRO_MIN_STOP_PCT:.1%}（手续费占比偏高）", setup=tag)
        if macro_3r and stop_pct > MACRO_MAX_STOP_PCT + 1e-12:
            return done("reject", f"macro_trend_3r：结构止损 {stop_pct:.2%} 超过 {MACRO_MAX_STOP_PCT:.1%}（宽止损衰竭区间，不做）", setup=tag)
        if stop_pct > MAX_STOP_PCT:
            return done("reject", f"结构止损 {stop_pct:.2%} 超过 {MAX_STOP_PCT:.0%}，日内不做", setup=tag)
        if target is None or ((target - entry) if long else (entry - target)) <= 0:
            return done("reject", "回撤起点的前高/前低已在入场价另一侧，没有目标空间", setup=tag)
        rr = abs(target - entry) / risk
        if rr < min_rr - 1e-9:
            return done("reject", f"到前{'高' if long else '低'}的盈亏比 {rr:.2f} 不足 {min_rr:g}（§10 空间不足）",
                        setup=tag)
        if macro_3r:
            runner_atr = None
            tp1 = round_to_tick(entry + MACRO_TP1_RR * risk if long else entry - MACRO_TP1_RR * risk, tick, up=not long)
            rr = abs(tp1 - entry) / risk
            tp2 = round_to_tick(entry + MACRO_TARGET_RR * risk if long else entry - MACRO_TARGET_RR * risk, tick, up=long)
            tp3 = None
            stages = []
        else:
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
            # r3.2 分段：TP3 在 TP2 外再一个 TP1 距离（留给行情延续）；前两段止损按 ATR 和结构位（波段点、支撑阻力、
            # 信号棒另一端）定，放不下就少段
            ladder = tp_ladder(long, entry, (tp1, tp2, round_to_tick(tp2 + (tp1 - entry), tick, up=long)), tick)
            tp3 = ladder[2] if len(ladder) == 3 else None
            # r3.18（用户 2026-12-01“放开跑”）：强趋势单（上面的 is_runner：§2.4 强 AIL + 放量、非试仓）末段 1/3 不设固定 TP3，
            # 交给 protect_profits 按峰值回撤 RUNNER_TRAIL_ATR 个 ATR 跟踪（放开 2R 封顶、让大趋势多吃）；弱 / 试仓单仍三段固定止盈。
            runner_atr = _atr_of(frame) if is_runner else None
            if is_runner:
                tp3 = None
            piv_hi, piv_lo = _pivots(bars[:40])
            struct = ([x for _, x in piv_lo] + list(feats.supports or ()) + [signal_bar.low]) if long else \
                ([x for _, x in piv_hi] + list(feats.resistances or ()) + [signal_bar.high])
            stages = stop_stages(long, entry, stop, _atr_of(frame), struct, tick)
        p = MACRO_ASSUMED_WIN_RATE if macro_3r else win_prob(rr)
        cw, cl = _costs()
        e = expectancy_r(p, rr, stop_pct, cw, cl)
        plan = {"order_type": "突破单", "order_direction": "做多" if long else "做空",
                "entry_price": entry, "stop_loss_price": stop, "take_profit_price": tp1,
                "take_profit_price_2": tp2, "take_profit_price_3": tp3, "stop_stages": stages,
                "runner": is_runner, "runner_atr": round(runner_atr, 8) if runner_atr else None,
                # r3.26（#3）：回踩单带上突破位和回踩标志——轮询层据此先确认突破、再等回踩入场（没回踩就不成交）；
                # 非回踩单 entry 就是突破点，pullback=False、照旧突破方向触发。
                "pullback": use_pb, "breakout_px": round_to_tick(brk, tick, up=long),
                "estimated_win_rate": round(p * 100),
                "trade_confidence": RULE_CONFIDENCE, "rr": round(rr, 3), "stop_pct": round(stop_pct, 5),
                "expectancy_r": round(e, 3), "expectancy_model": "一张结构止损 + TP1（分段出场未计入）",
                "trial_reasons": list(trial),
                "tier": tier, "signal_tf": signal_tf, "stance": stance,
                # 周期触发后按现价重算期望要用（r2.6.1）：突破单吃单入场的两侧成本
                "cost_win_pct": round(cw, 6), "cost_loss_pct": round(cl, 6)}
        if macro_3r:
            plan["entry_profile"] = "macro_trend_3r"
        note("10.3", "是" if e > 0 else "否",
             f"{tier}单：胜率 {p:.0%}、RR {rr:.2f}、止损 {stop_pct:.2%}，扣成本后期望 {e:+.3f}R")
        note("STG", "是", f"止损 {len(stages) + 1} 段 {stages + [stop]}；止盈 {[x for x in (tp1, tp2, tp3) if x]}")
        if e <= 0:
            return done("reject", f"扣成本后期望 {e:+.3f}R 不为正（§10.3）", setup=tag, plan=plan)
        from pa_agent.util import trade_metrics as tm
        if macro_3r:
            errs = tm.validate_order_trade_metrics(
                dict(plan), apply_rr_cap_adjustment=False
            )
        else:
            # Legacy pricing already checked expectancy with its own unrounded probability.
            errs = [x for x in tm.validate_order_trade_metrics(dict(plan), apply_rr_cap_adjustment=False)
                    if "trader equation" not in x]
        if errs:
            return done("reject", "价位校验不通过：" + "；".join(errs)[:300], setup=tag, plan=plan)
        return done("trade", f"{tag} {'做多' if long else '做空'}（{tier}单，{signal_tf} 信号棒）：突破单 {entry}，"
                             f"止损 {stop}，TP1 {tp1}（{rr:.2f}R）" + (f"（试仓：{'；'.join(trial)}）" if trial else ""),
                    setup=tag, plan=plan)

    side_cn = "做多" if long else "做空"
    geo = {f.seq: f for f in compute_kline_geometry_features(frame)}
    f92 = judge_signal_bar_direction(1, side_cn, geo)
    note("9.2", f92.answer, f92.reason)
    f93 = judge_signal_bar_length(1, geo) if f92.answer == "是" else None
    if f93 is not None:
        note("9.3", f93.answer, f93.reason)
    main_tf = getattr(frame, "timeframe", "") or "主周期"
    if f92.answer == "是" and f93.answer != "是":
        return price(bars[0], "确认", main_tf, bars)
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
    return price(early_frame.bars[0], "提前", early_tf, early_frame.bars)


# ── 区间系统（2026-11-30 r3.0：股票合约，正股不交易的时段）──────────────────────────────────────
# 用户的手动打法：下沿开多 → 到上沿空单成交时平多 → 回到下沿多单成交时平空，往复，结合 K 线状态。
# 这就是 Brooks 的区间打法（规则书 §11.3：交易区间用限价单，低买高卖）：区间要先走出来（上下沿各碰过几次）
# 再在两头反着做；区间里多数突破会失败，所以两头挂单多数时候是对的；真突破时止损在区间外认赔，之后先停一停。
# 阈值是 Brooks 定性规则的保守落地，不用历史数据调参。
DEFAULT_RANGE_MODE = "structure"
RANGE_LOOKBACK = 60          # 区间看最近 60 根 5m K 线（约 5 小时）。r3.27（用户 2026-12-02「改成 60 先」）：100→60。
#                              回测(审查/range_lookback_sweep.py，25 符号×8.5 天 5m)显示 60 与 100 合格区间数≈持平(748 vs 769)、
#                              期望在噪声内(48 反更差=非单调)；更短(48/36)合格数反降(短窗口凑不够每边≥2 次碰沿)、更多被最小止损门砍。
#                              60 是"和 100 持平、不明显变差"那档，先试。RANGE_MIN_TOUCHES=2 与前后三分之一结构闸不动(挡假区间的关键)。
#                              原：100（用户 2026-11-30 定；更早初稿 24）。注：本值在 test_safety_bounds.LOCKED_R30_ENGINE 锁着，
#                              本次按用户明确要求同步解锁改 60。
RANGE_MIN_TOUCHES = 2        # 上沿、下沿各至少碰过 2 次（确认过的波段高点 / 低点落在边缘区域）
RANGE_EDGE_ZONE = 0.25       # 离边缘不超过区间高度的 1/4 算“碰到边”
RANGE_TOUCH_GAP = 3          # 两次碰边至少隔 3 根 K 线才算两次
RANGE_MIN_HEIGHT_ATR = 2.0   # 区间高度至少 2 个 ATR（再窄就是噪音，不是区间）
RANGE_TWO_SIDED_MIN_ATR = 3.0   # r3.16（用户 2026-12-01“窄区间退单边”）：高度 >= 3 个 ATR 才两头都挂；2–3 ATR 的窄区间插针易把两腿都扫掉，只挂占优的一边
RANGE_TWO_SIDED_MAX_BIAS = 1    # r3.21（用户“区间内多空双吃”）：|score| > 此值才只挂顺势一腿。score=§2.3方向±1 + 成交量±1，范围 -2..2；=1 → 弱偏向(|score|<=1)仍两头双吃(干净震荡低买高卖、利益最大)、只有强趋势(|score|=2，方向与成交量都偏同一边)才单腿。双杀另由「一腿止损→连亏冷却撤掉另一腿」防(register_range_setups)
# r3.23 真·两档区间入场（用户 2026-12-01 定「开新 session 专门做」）：每边拆两档——内档可靠(退回 r3.19
# 前的 15%、找回为追好价牺牲掉的参与度)、边缘档更好价(r3.19 的 8%)。两档共享结构止损、各用对面同档价做
# TP3/exit；在交易所净成一个仓位，由 guard 按仓位 avgPx 一致管理。深度先占位，确切值等 loss/MFE 与成交率
# 数据出来再调（就是常量）。仓位分配(内档整仓 + 边缘档加码半仓)在 auto_trade_cycle.RANGE_EDGE_TIER_WEIGHT。
RANGE_INNER_INSET = 0.15     # 内档（保底、先成交那档）：入场挂在边缘往里 15%
RANGE_EDGE_INSET = 0.08      # 边缘档（更靠边、价更好那档）：入场挂在边缘往里 8%（= r3.19 的单档位置）
RANGE_STOP_BUFFER = 0.20     # 止损在边缘外 20% 处（区间的假突破常常刺出去一点再回来）
RANGE_TF = "5m"
RANGE_PUSH_VOLUME_RATIO = 2.0   # K1 放量（≥ 前 20 根均量的 2 倍）冲向一边：那一边先不挂反手单（用户 2026-11-30 定加成交量）
VOLUME_AVG_BARS = 20


def volume_state(bars, n: int = VOLUME_AVG_BARS) -> dict:
    """K1 的成交量和前 n 根的基准量（中位数；量比 = K1 / 基准量）。两套规则都记下来，供以后用真实数据判断成交量
    有没有用；区间系统现在用它把关“放量冲边”。用中位数不用平均数（r3.1 复审修正）：休市时股票合约很多 K 线没成交，
    平均数会被拉得很低、一张小单就算放量；中位数为 0 或数据缺失时 ratio 为 None（不判断）。"""
    def vol(b):
        try:
            v = float(getattr(b, "volume", 0) or 0)
        except (TypeError, ValueError):
            return 0.0
        return v if v == v else 0.0
    prev = sorted(vol(b) for b in bars[1:n + 1])
    v1 = vol(bars[0]) if bars else 0.0
    base = 0.0
    if prev:
        m = len(prev) // 2
        base = prev[m] if len(prev) % 2 else (prev[m - 1] + prev[m]) / 2
    return {"k1": round(v1, 4), "base": round(base, 4) if base > 0 else None, "bars": len(prev),
            "ratio": (v1 / base) if base > 0 else None}


RANGE_SIDE_VOLUME_RATIO = 1.2   # 选边（r3.2）：最近 20 根阳线量 ≥ 阴线量的 1.2 倍算买方占优，反过来算卖方占优


def volume_balance(bars, n: int = VOLUME_AVG_BARS) -> dict:
    """最近 n 根已收盘 K 线里阳线的成交量对阴线的成交量（r3.2 区间选边用）。ratio = 阳线量 / 阴线量；
    只有一边有量时为 inf 或 0；两边都没有量为 None。"""
    up = down = 0.0
    for b in bars[:n]:
        try:
            v = float(getattr(b, "volume", 0) or 0)
            c, o = float(b.close), float(b.open)
        except (TypeError, ValueError):
            continue
        if v != v or v <= 0:
            continue
        if c > o:
            up += v
        elif c < o:
            down += v
    ratio = None if up <= 0 and down <= 0 else (math.inf if down <= 0 else up / down)
    return {"up": round(up, 4), "down": round(down, 4), "ratio": ratio}


def range_side_bias(direction: str, vb: dict) -> tuple[int, str]:
    """区间方向偏向（§2.3 近端方向 +1 多 / −1 空，加成交量阳线量对阴线量 +1 / −1）。返回 (得分, 说明)。
    r3.2 曾据此只挑一边挂；r3.14（用户 2026-11-30“两边同时挂单”）起两头都挂，这里只算出来记进 side_pick 供分析。"""
    k = 1 if direction == "bullish" else -1 if direction == "bearish" else 0
    r = (vb or {}).get("ratio")
    v = 0 if r is None else 1 if r >= RANGE_SIDE_VOLUME_RATIO else -1 if r <= 1 / RANGE_SIDE_VOLUME_RATIO else 0
    rtxt = "—" if r is None else ("∞" if r == math.inf else f"{r:.2f}")
    return k + v, f"近端方向 {direction or '无'}、阳线量 / 阴线量 {rtxt}"


def bar_push(bars, vol=None):
    """K1 是不是朝一边的强推（K 线 + 成交量）：返回 "bullish" / "bearish" / None。"""
    if not bars:
        return None
    k = bars[0]
    try:
        o, h, lo, c = float(k.open), float(k.high), float(k.low), float(k.close)
    except (TypeError, ValueError, AttributeError):
        return None
    span = h - lo
    if span <= 0 or abs(c - o) < RANGE_RUNNER_BODY_FRAC * span:
        return None
    r = (vol or volume_state(bars)).get("ratio")
    if r is None or r < RANGE_PUSH_VOLUME_RATIO:
        return None
    if c > o and c >= h - 0.25 * span:
        return "bullish"
    if c < o and c <= lo + 0.25 * span:
        return "bearish"
    return None


def _pivots(bars) -> tuple[list, list]:
    """确认过的波段高点 / 低点（两边各有 1 根邻居、比两边都高 / 低；与 PA market_features 同一定义，
    但不认窗口两端还没确认的那根）。bars 新到旧；返回 ([(下标, 价)], [(下标, 价)])，下标 0 = K1。"""
    highs, lows = [], []
    for i in range(1, len(bars) - 1):
        h, lo = float(bars[i].high), float(bars[i].low)
        if h > float(bars[i - 1].high) and h > float(bars[i + 1].high):
            highs.append((i, h))
        if lo < float(bars[i - 1].low) and lo < float(bars[i + 1].low):
            lows.append((i, lo))
    return highs, lows


def _touch_count(points, gap: int = RANGE_TOUCH_GAP) -> int:
    """碰边次数：相隔不足 gap 根的算同一次。"""
    count, last = 0, None
    for i in sorted(i for i, _ in points):
        if last is None or i - last >= gap:
            count += 1
            last = i
    return count


def _atr_of(frame) -> float | None:
    """K1 的 ATR14：优先用快照自带的指标，没有就按 K 线现算（真实波幅的简单平均）。"""
    atr = tuple(getattr(getattr(frame, "indicators", None), "atr14", ()) or ())
    if atr and atr[0] == atr[0] and atr[0] and atr[0] > 0:
        return float(atr[0])
    bars = frame.bars
    trs = []
    for i in range(min(14, len(bars) - 1)):
        b, prev = bars[i], bars[i + 1]
        trs.append(max(float(b.high) - float(b.low), abs(float(b.high) - float(prev.close)),
                       abs(float(b.low) - float(prev.close))))
    return sum(trs) / len(trs) if trs else None


def _range_plan(long: bool, entry: float, exit_px: float, mid: float, stop: float, tick: float,
                close: float, cw: float, cl: float, atr=None, structure=(), min_d: float = 0.0):
    """一边的区间单计划：entry 入场挂单价，exit_px 对面边缘的挂单价（r3.2 起是 TP3）。
    返回 (plan, None) 或 (None, 不做的原因)。"""
    side = "多" if long else "空"
    if (long and close <= entry) or (not long and close >= entry):
        return None, f"现价 {close} 已越过{side}单挂单价 {entry}（只做挂单会直接吃单），本轮不挂{side}单"
    risk = abs(entry - stop)
    stop_pct = risk / entry
    if stop_pct < MIN_STOP_PCT - 1e-12:
        return None, f"{side}单止损 {stop_pct:.2%} 不足 {MIN_STOP_PCT:.1%}（区间太窄，手续费占比太高）"
    if stop_pct > MAX_STOP_PCT:
        return None, f"{side}单止损 {stop_pct:.2%} 超过 {MAX_STOP_PCT:.0%}，区间太宽，不做"
    tp1 = round_to_tick(mid, tick, up=not long)
    rr = abs(tp1 - entry) / risk
    if rr < MIN_RR - 1e-9:   # 取整把盈亏比压到 1 以下时，TP1 往外挪到正好 1R
        tp1 = round_to_tick(entry + MIN_RR * risk if long else entry - MIN_RR * risk, tick, up=long)
        rr = abs(tp1 - entry) / risk
    if (long and exit_px <= tp1) or (not long and exit_px >= tp1):
        return None, f"{side}单对面挂单价 {exit_px} 不在 TP1 {tp1} 外侧（区间太窄）"
    # r3.2 分段止盈：TP1 中线，TP2 走到对面挂单价的四分之三，TP3 对面挂单价（挤在一起的合并成两段）；
    # 前两段止损按 ATR 和结构位（区间边缘、碰边的波段点）定，放不下就少段
    tp2_raw = round_to_tick(entry + RANGE_TP2_FRAC * (exit_px - entry), tick, up=not long)
    ladder = tp_ladder(long, entry, (tp1, tp2_raw, exit_px), tick)
    tp2 = ladder[1] if len(ladder) > 1 else exit_px
    tp3 = ladder[2] if len(ladder) > 2 else None
    stages = stop_stages(long, entry, stop, atr, structure, tick, min_d=min_d)
    rr = min(rr, MAX_RR)
    p = win_prob(rr)
    e = expectancy_r(p, rr, stop_pct, cw, cl)
    plan = {"order_type": "区间单", "order_direction": "做多" if long else "做空",
            "entry_price": entry, "stop_loss_price": stop, "take_profit_price": tp1,
            "take_profit_price_2": tp2, "take_profit_price_3": tp3, "stop_stages": stages,
            "estimated_win_rate": round(p * 100),
            "trade_confidence": RULE_CONFIDENCE, "rr": round(rr, 3), "stop_pct": round(stop_pct, 5),
            "expectancy_r": round(e, 3), "expectancy_model": "一张结构止损 + TP1（分段出场未计入）",
            "tier": "区间", "signal_tf": RANGE_TF, "stance": "区间",
            "cost_win_pct": round(cw, 6), "cost_loss_pct": round(cl, 6)}
    if e <= 0:
        return None, f"{side}单扣成本后期望 {e:+.3f}R 不为正（区间高度不够覆盖手续费）"
    from pa_agent.util import trade_metrics as tm
    # 价位校验按限价单做；方程已按挂单成本算过（同 decide 的做法，去掉方程那一条）
    errs = [x for x in tm.validate_order_trade_metrics(dict(plan, order_type="限价单"),
                                                       apply_rr_cap_adjustment=False)
            if "trader equation" not in x]
    if errs:
        return None, f"{side}单价位校验不通过：" + "；".join(errs)[:200]
    return plan, None


def range_net_rr_profile_enabled() -> bool:
    return os.getenv("PA_ENTRY_PROFILE", "").strip().lower() == "range_net_rr"


def range_plan_meets_net_rr(side: str, plan: dict) -> tuple[bool, str]:
    """Compare net TP1 profit with loss at the structural stop, both per unit."""
    fields = ("entry_price", "stop_loss_price", "take_profit_price", "cost_win_pct", "cost_loss_pct")
    if not isinstance(plan, dict):
        return False, "计划缺失"
    try:
        values = [plan[key] for key in fields]
        if any(isinstance(value, bool) for value in values):
            return False, "计划价格或费用无效"
        entry, stop, tp1, cw, cl = map(float, values)
    except (KeyError, TypeError, ValueError, OverflowError):
        return False, "计划价格或费用无效"
    if not all(map(math.isfinite, (entry, stop, tp1, cw, cl))) or min(entry, stop, tp1) <= 0 or min(cw, cl) < 0:
        return False, "计划价格或费用无效"
    if not ((side == "long" and stop < entry < tp1) or (side == "short" and tp1 < entry < stop)):
        return False, "方向与入场、止损或 TP1 价位不符"
    net_win = abs(tp1 - entry) - entry * cw
    net_loss = abs(entry - stop) + entry * cl
    if not (math.isfinite(net_win) and math.isfinite(net_loss)):
        return False, "扣费后盈亏无效"
    passed = net_win >= net_loss
    return passed, (f"TP1 净收益 {net_win:.8g} / 结构止损净损失 {net_loss:.8g}，"
                    f"净赔率 {net_win / net_loss:.8g} {'≥' if passed else '<'} 1")


def decide_range(frame: Any, tick: float | None = None, *, structure: dict | None = None) -> dict:
    """区间系统（r3.0）：对 5m 已收盘 K 线（bars[0] = K1）判断是不是走出来的交易区间，是的话给出两头的
    限价单计划（plans 里的 long / short，可能只有一边）。结论 trade / wait / reject。
    顺序：数据（§1.1）→ 铁丝网（§6.4）→ 强 Always In（在走趋势）→ 区间高度 ≥ 2 ATR → K1 没收在区间外
    → 上下沿各碰过 2 次 → 两头定价：入场在边缘往里 15%，止损在边缘外 20%，TP1 中线，TP2 对面挂单价
    （= 反手价）；胜率用同一套 Brooks 经验值，交易者方程按挂单入场的成本算。"""
    from pa_agent.ai.decision_nodes import (check_preflight_data, judge_always_in, judge_direction,
                                            judge_momentum_strength)
    from pa_agent.ai.market_features import compute_simple_market_features

    checks: list = []

    def note(node: str, answer: str, text: str) -> None:
        checks.append({"node": node, "answer": answer, "note": text[:200]})

    ctx: dict = {}
    geometry = None
    net_rr_profile = range_net_rr_profile_enabled()
    if isinstance(structure, dict):
        geometry = {"mode": "structure", "structure_id": structure.get("id"),
                    "status": structure.get("status"), "high": structure.get("high"),
                    "low": structure.get("low"), "touches_high": structure.get("touches_high", 0),
                    "touches_low": structure.get("touches_low", 0),
                    "crossings": structure.get("crossings", 0), "last_ts": structure.get("last_ts")}

    def done(outcome: str, reason: str, **extra) -> dict:
        return {"engine": ENGINE_VERSION, "kind": "range", "stance": "区间", "outcome": outcome,
                "reason": reason, "checks": checks, "setup": "区间", "plan": None,
                "plans": extra.pop("plans", {}), "range": extra.pop("range", geometry),
                "volume": ctx.get("volume"), "push": ctx.get("push"), **extra}

    pre = check_preflight_data(frame)
    if not pre.ok:
        note("1.1", "否", pre.reason)
        return done("wait", f"数据不足（§1.1）：{pre.reason}")
    bars = frame.bars
    ctx["volume"] = volume_state(bars)
    ctx["push"] = bar_push(bars, ctx["volume"])   # r3.6：每个结论都带上（拿着区间仓时周期用它判断要不要让最后三分之一跟着走）
    if net_rr_profile and not isinstance(structure, dict):
        reason = "range_net_rr 需要已确认的结构区间，等待结构数据"
        note("range_net_rr", "否", reason)
        return done("wait", reason)
    if structure is None and len(bars) < RANGE_LOOKBACK + 1:
        return done("wait", f"K 线不足 {RANGE_LOOKBACK + 1} 根")
    tick = _tick_of(frame, tick)
    feats = compute_simple_market_features(frame)
    if feats.barbwire_candidate:
        note("6.4", "是", f"铁丝网评分 {feats.barbwire_score:.2f}")
        return done("wait", "铁丝网（§6.4），观望")
    f24 = judge_always_in(frame)
    rs = f24.reason or ""
    note("2.4", f24.answer, f24.branch or "无")
    if f24.branch in ("AIL", "AIS") and ("强AIL" in rs or "强AIS" in rs):
        return done("wait", f"§2.4 强 {f24.branch}：在走趋势，不是区间，不做两头")
    # P1-2/3（r3.24 审计）：§2.4 有（弱/中）AIL/AIS = 有趋势在推（强的上面已 wait），逆势腿别去 fade——
    # 只保留顺 Always-In 方向那腿。纯震荡（§2.4 无分支，ai_dir=None）仍按 r3.21 弱偏向两头双吃。
    ai_dir = "long" if f24.branch == "AIL" else "short" if f24.branch == "AIS" else None
    if structure is None:
        win = bars[:RANGE_LOOKBACK]
        hi = max(float(b.high) for b in win)
        lo = min(float(b.low) for b in win)
    else:
        if structure.get("last_ts") != bars[0].ts_open:
            return done("wait", "结构状态与最新收盘 K 线不同步")
        if structure.get("status") != "confirmed":
            return done("wait", structure.get("reason") or "等待区间结构确认")
        hi, lo = structure.get("high"), structure.get("low")
        if (not structure.get("id") or not isinstance(hi, (int, float)) or not isinstance(lo, (int, float))
                or not math.isfinite(hi) or not math.isfinite(lo) or not 0 < lo < hi):
            return done("wait", "已确认结构的边界或编号无效")
    height = hi - lo
    mid = (hi + lo) / 2
    atr = _atr_of(frame)
    if height <= 0 or not atr:
        return done("wait", "区间高度或 ATR 算不出")
    rng = {"high": hi, "low": lo, "height": round(height, 8), "height_pct": round(height / mid, 5),
           "atr": round(atr, 8), "height_atr": round(height / atr, 2)}
    if geometry is None:
        rng["bars"] = RANGE_LOOKBACK
    else:
        rng.update(geometry)
    if height < RANGE_MIN_HEIGHT_ATR * atr:
        return done("wait", f"区间高度只有 {height / atr:.1f} 个 ATR（至少 {RANGE_MIN_HEIGHT_ATR:g}），太窄",
                    range=rng)
    k1 = bars[0]
    if structure is None:
        prev = win[1:]
        if float(k1.close) > max(float(b.high) for b in prev) or float(k1.close) < min(float(b.low) for b in prev):
            return done("wait", "K1 收在前面的区间之外：可能在突破，等它失败或走出来", range=rng)
        highs, lows = _pivots(win)
        top = [p for p in highs if p[1] >= hi - RANGE_EDGE_ZONE * height]
        bottom = [p for p in lows if p[1] <= lo + RANGE_EDGE_ZONE * height]
        th, tl = _touch_count(top), _touch_count(bottom)
        # 横盘要走满整个窗口（r3.0 区间看 100 根后加）：上下沿在前半段和后半段都碰过。只在一头碰、另一头后来
        # 才碰（先碰下沿、后碰上沿）是趋势里的一段——2026-11-29 周日 SOXL 从 35.7 涨到 38.46 就是这样，
        # 按 100 根的高低点在上沿挂空会一路被打止损（回放看到的）
        third = len(win) // 3   # r3.1 审查修正：前后各三分之一（原来按一半切，中间一次大摆动也能过关）
        old_from = len(win) - third
        spread = {"high_new": any(i < third for i, _ in top), "high_old": any(i >= old_from for i, _ in top),
                  "low_new": any(i < third for i, _ in bottom), "low_old": any(i >= old_from for i, _ in bottom)}
        rng.update(touches_high=th, touches_low=tl, spread=spread)
        note("11.3", "是" if min(th, tl) >= RANGE_MIN_TOUCHES else "否",
             f"区间 {lo:.6g}–{hi:.6g}（{height / mid:.2%}，{height / atr:.1f} ATR），上沿碰 {th} 次、下沿碰 {tl} 次")
        if th < RANGE_MIN_TOUCHES or tl < RANGE_MIN_TOUCHES:
            return done("wait", f"区间还没走出来：上沿碰了 {th} 次、下沿碰了 {tl} 次（各需 ≥{RANGE_MIN_TOUCHES}）",
                        range=rng)
        if not all(spread.values()):
            miss = "、".join(n for k, n in (("high_old", "最早三分之一没碰过上沿"), ("high_new", "最近三分之一没碰过上沿"),
                                           ("low_old", "最早三分之一没碰过下沿"), ("low_new", "最近三分之一没碰过下沿"))
                             if not spread[k])
            return done("wait", f"没有横盘走满 {len(win)} 根（{miss}）：更像趋势里的一段，不是区间", range=rng)
    else:
        th, tl = rng["touches_high"], rng["touches_low"]
        if not lo <= float(k1.close) <= hi or min(th, tl) < RANGE_MIN_TOUCHES:
            return done("wait", "结构触边未确认或最新收盘价已越界", range=rng)
        note("6.1", "是", f"结构 {rng['structure_id']} 上沿测试 {th} 次，下沿测试 {tl} 次")
    # r3.23 两档各自的入场价：内档往里 15%（保底）、边缘档往里 8%（更好价）。买侧向下取整、卖侧向上，同 r3.0。
    buy_inner = round_to_tick(lo + RANGE_INNER_INSET * height, tick, up=False)
    buy_edge = round_to_tick(lo + RANGE_EDGE_INSET * height, tick, up=False)
    sell_inner = round_to_tick(hi - RANGE_INNER_INSET * height, tick, up=True)
    sell_edge = round_to_tick(hi - RANGE_EDGE_INSET * height, tick, up=True)
    long_stop = round_to_tick(lo - RANGE_STOP_BUFFER * height, tick, up=False)
    short_stop = round_to_tick(hi + RANGE_STOP_BUFFER * height, tick, up=True)
    cw, cl = _costs(0.0)   # 只做挂单入场（maker）：成本就是 trade_metrics 的两侧成本，不加突破单的吃单差额
    # 不接强推（用户 2026-11-30：挂单要动态调整，不然亏损最大化）：最近几根朝一边冲得猛（§2.3 方向 + §2.5 惯性强），
    # 那一边的反手单先不挂——Brooks：强突破更可能成功，别去接；冲劲过了下一轮再挂
    direction, f23 = judge_direction(frame)
    f25 = judge_momentum_strength(frame, direction=direction)
    note("2.3", f23.answer, direction)
    note("2.5", f25.answer, f25.branch or "")
    push = direction if (f25.answer == "是" and direction in ("bullish", "bearish")) else None
    # 放量冲边也不接（用户 2026-11-30 定加成交量）：K1 量 ≥ 前 20 根均量 RANGE_PUSH_VOLUME_RATIO 倍，阳线冲上沿、
    # 阴线冲下沿——放量的突破更可能是真的。只会少做，不会多做
    vol = ctx["volume"]
    vol_push = None
    if vol.get("ratio") is not None and vol["ratio"] >= RANGE_PUSH_VOLUME_RATIO:
        # 只有冲向那一边才算（r3.1 复审修正：原来不看位置，区间底部一根放量反弹的阳线也会撤掉上沿的空单）：
        # 放量阳线收在区间上半部 = 冲向上沿，放量阴线收在下半部 = 冲向下沿
        c, op = float(k1.close), float(k1.open)
        vol_push = "bullish" if (c > op and c >= mid) else "bearish" if (c < op and c <= mid) else None
        note("VOL", "是" if vol_push else "否", f"K1 放量 {vol['ratio']:.2f} 倍（{vol_push or '没冲向边缘'}）")
    vol = dict(vol, ratio=round(vol["ratio"], 2) if vol.get("ratio") is not None else None)
    ctx["volume"] = vol
    plans, why = {}, []
    # r3.23 每边两档：内档(保底,15%) + 边缘档(更好价,8%)。两档各用对面同档价做 exit/TP3、共享结构止损；
    # 强推 / 放量冲边过滤仍按整边来（朝某边的强突破，那一边两档都不挂）。plans[side] = 该边的 tier 计划 list。
    sides = (("long", True, buy_inner, buy_edge, sell_inner, sell_edge, long_stop, lo),
             ("short", False, sell_inner, sell_edge, buy_inner, buy_edge, short_stop, hi))
    for side, long, inner_entry, edge_entry, inner_exit, edge_exit, stop, edge in sides:
        if (vol_push == "bullish" and not long) or (vol_push == "bearish" and long):
            why.append(f"K1 放量 {vol['ratio']:g} 倍{'冲向上沿，先不挂空' if vol_push == 'bullish' else '冲向下沿，先不挂多'}"
                       "（放量突破更可能成功）")
            continue
        if (push == "bullish" and not long) or (push == "bearish" and long):
            why.append(f"{'多' if push == 'bullish' else '空'}头惯性强（§2.3 {direction}、§2.5 是），"
                       f"{'上沿先不挂空' if push == 'bullish' else '下沿先不挂多'}（强推不去接）")
            continue
        # r3.2 审查修正：区间单的前两段止损至少在边缘外 RANGE_STAGE_EDGE_GAP 个区间高度（边缘本身不当结构位：刺出去
        # 一两跳再回来是区间里最常见的假突破）。两档各自独立过校验：浅回踩只内档有效、现价已越过内档时只边缘档有效。
        side_plans = []
        for tier, entry, exit_px in (("inner", inner_entry, inner_exit), ("edge", edge_entry, edge_exit)):
            p, w = _range_plan(long, entry, exit_px, mid, stop, tick, float(k1.close), cw, cl, atr=atr, structure=(),
                               min_d=abs(entry - edge) + RANGE_STAGE_EDGE_GAP * height)
            if p:
                p["range_tier"] = tier   # 内 / 边缘档标签（不覆盖 Brooks 的 plan["tier"]="区间"）
                side_plans.append(p)
            else:
                why.append(f"{'内' if tier == 'inner' else '边缘'}档：{w}")
        if side_plans:
            plans[side] = side_plans
    # r3.14（用户 2026-11-30“两边同时挂单”）：区间两头都挂——放开 r3.2 的「每标的同一时间只做一个方向」单边挑选。
    # 上面的强推（§2.3/§2.5）和放量冲边过滤照旧（朝某一边的强突破，那一边本轮不挂），留下来的两头都挂；到对面
    # 边缘时旧仓止盈、反手单成交（manage_range_orders 的反手收尾平掉先开的那笔）。方向偏向（range_side_bias）仍算
    # 出来记进 side_pick 供分析，但不再据此丢边（不挂的一边由上面的强推/放量过滤决定）。
    vb = volume_balance(bars)
    score, bias_txt = range_side_bias(direction, vb)
    # r3.16 窄区间退单边 + r3.21（用户“区间内多空双吃”）偏向退单边：区间太窄（插针双杀）或强趋势（range_side_bias
    # |score| > RANGE_TWO_SIDED_MAX_BIAS=1，即 §2.3 方向与成交量都偏同一边）时，只挂占优那一腿、逆势腿不挂；弱偏向 /
    # 无偏向（|score| <= 1）的宽区间照旧两头都挂双吃、到对面边缘反手（干净震荡低买高卖利益最大）。双杀由连亏冷却兜。
    narrow = height < RANGE_TWO_SIDED_MIN_ATR * atr
    biased = abs(score) > RANGE_TWO_SIDED_MAX_BIAS
    # P1-2/3（r3.24 审计）：§2.4 有弱/中 AIL/AIS 趋势时，逆势腿不 fade——只留顺 Always-In 方向那腿；顺势腿若已被
    # 强推/放量过滤掉、只剩逆势腿，也撤掉不留。纯震荡（ai_dir=None）仍按 r3.21 弱偏向双吃 / 窄区间 / 强偏向单腿逻辑。
    if ai_dir is not None and plans:
        if ai_dir in plans:
            if len(plans) == 2:
                why.append(f"§2.4 {f24.branch} 弱趋势（非强），逆势腿不 fade，只挂{'多' if ai_dir == 'long' else '空'}单")
                plans = {ai_dir: plans[ai_dir]}
        else:   # 顺势腿被过滤、只剩逆势腿
            drp = next(iter(plans))
            why.append(f"§2.4 {f24.branch} 弱趋势，仅剩的{'多' if drp == 'long' else '空'}逆势腿不挂")
            plans = {}
    elif len(plans) == 2 and (narrow or biased):
        if score > 0:
            keep = "long"
        elif score < 0:
            keep = "short"
        else:   # score=0（只会在 narrow 时到这）：挂离现价近的一边
            c = float(k1.close)
            keep = "long" if (c - plans["long"][0]["entry_price"]) <= (plans["short"][0]["entry_price"] - c) else "short"
        why.append((f"有方向偏向（{bias_txt}）" if biased else f"区间偏窄（{height / atr:.1f} ATR < {RANGE_TWO_SIDED_MIN_ATR:g}）")
                   + f"，只挂{'多' if keep == 'long' else '空'}单")
        plans = {keep: plans[keep]}
    all_net_filtered = False
    if net_rr_profile and plans:
        # Select the native side first. Rejecting its tiers must never promote the opposite side.
        candidates, plans = plans, {}
        for side, tiers in candidates.items():
            for plan in tiers:
                passed, detail = range_plan_meets_net_rr(side, plan)
                detail = f"{side} {plan['range_tier']}：{detail}"
                note("range_net_rr", "是" if passed else "否", detail)
                if passed:
                    plans.setdefault(side, []).append(dict(plan, entry_profile="range_net_rr"))
                else:
                    why.append(detail)
        all_net_filtered = not plans
    side_pick = {"score": score, "direction": direction, "bias": bias_txt,
                 "vol_ratio": None if vb["ratio"] is None else (999.0 if vb["ratio"] == math.inf else round(vb["ratio"], 3)),
                 "pick": "both" if len(plans) == 2 else next(iter(plans), None)}
    for side, side_plans in plans.items():
        for p in side_plans:
            note("10.3", "是", f"{side} {'内' if p['range_tier'] == 'inner' else '边缘'}档：{p['entry_price']} 止损 "
                               f"{p['stop_loss_price']} TP1 {p['take_profit_price']}"
                               f"（{p['rr']}R，胜率 {p['estimated_win_rate']}%，期望 {p['expectancy_r']:+.3f}R）")
    rng["side_pick"] = side_pick
    if not plans:
        return done("wait" if all_net_filtered else "reject", "；".join(why), range=rng)
    desc = "、".join(f"{'多' if s == 'long' else '空'}单挂 " + "/".join(str(p["entry_price"]) for p in side_plans)
                    for s, side_plans in plans.items())
    return done("trade", f"区间 {lo:.6g}–{hi:.6g}（{height / mid:.2%}，{height / atr:.1f} ATR，上沿碰 {th} 次、"
                         f"下沿碰 {tl} 次）：{desc}" + (f"（{'；'.join(why)}）" if why else ""),
                plans=plans, range=rng)
