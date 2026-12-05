"""Risk/reward and estimated win-rate helpers for trading decisions."""
from __future__ import annotations

import math
import os
from typing import Any


def is_long_direction(direction: object) -> bool | None:
    """Return True for long, False for short, None if unknown."""
    text = str(direction or "").strip().lower()
    if not text:
        return None
    if "多" in text or text in ("long", "buy", "bull"):
        return True
    if "空" in text or text in ("short", "sell", "bear"):
        return False
    return None


def _finite_positive(value: object) -> bool:
    """True when *value* is a real, finite, positive number (bool excluded)."""
    if isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(number) and number > 0


def compute_risk_reward(
    entry: object,
    take_profit: object,
    stop_loss: object,
    direction: object,
) -> dict[str, float | str] | None:
    """Compute risk/reward distances and reward:risk ratio (盈亏比).

    Returns None when prices are invalid or risk is zero.
    """
    try:
        e = float(entry)
        tp = float(take_profit)
        sl = float(stop_loss)
    except (TypeError, ValueError):
        return None

    long = is_long_direction(direction)
    if long is True:
        risk = e - sl
        reward = tp - e
    elif long is False:
        risk = sl - e
        reward = e - tp
    else:
        if tp > e and sl < e:
            risk = e - sl
            reward = tp - e
        elif tp < e and sl > e:
            risk = sl - e
            reward = e - tp
        else:
            return None

    if risk <= 0 or reward <= 0:
        return None

    ratio = reward / risk
    return {
        "risk": risk,
        "reward": reward,
        "ratio": ratio,
        "ratio_text": f"{ratio:.2f} : 1",
    }


def format_estimated_win_rate(decision: dict[str, Any]) -> str | None:
    """Format model-provided estimated_win_rate (0–100) for display."""
    value = decision.get("estimated_win_rate")
    if value is None or value == "":
        return None
    try:
        pct = max(0, min(100, int(float(str(value).strip()))))
    except (ValueError, TypeError):
        return None
    return f"{pct}%"


def format_estimated_win_rate_reasoning(decision: dict[str, Any]) -> str:
    return str(decision.get("estimated_win_rate_reasoning", "") or "").strip()


# Lower cap: reward must be at least equal to risk (1:1) for any stance.
MIN_RISK_REWARD_RATIO = 1.0
# Upper cap on TP1 reward:risk — enforced by widening stop, not by shrinking TP1.
# 2026-11-28 10:11 用户让放宽：1.0 会把模型 2:1 的计划强行磨成 1:1，
# 胜率 42% 时方程期望变负、10.3 否决，PA 几乎永不下单；放到 2.0 让结构止损原样保留。
MAX_TP1_RISK_REWARD_RATIO = 2.0


def min_risk_reward_ratio(decision_stance: str | None = None) -> float:
    """Minimum reward:risk ratio required to place an order (same for all stances)."""
    _ = decision_stance  # kept for call-site compatibility
    return MIN_RISK_REWARD_RATIO


def max_risk_reward_ratio() -> float | None:
    """Maximum TP1 reward:risk after program stop adjustment."""
    return MAX_TP1_RISK_REWARD_RATIO


def widen_stop_for_tp1_rr_cap(
    entry: float,
    take_profit: float,
    stop_loss: float,
    direction: object,
    *,
    tick: float | None = None,
) -> float | None:
    """Move stop outward so TP1 RR <= MAX_TP1_RISK_REWARD_RATIO (entry/TP unchanged).

    Long: lower stop; short: raise stop. Returns None if geometry cannot be fixed.
    """
    import math

    rr = compute_risk_reward(entry, take_profit, stop_loss, direction)
    if rr is None:
        return None
    ratio = float(rr["ratio"])
    if ratio <= MAX_TP1_RISK_REWARD_RATIO + 1e-9:
        return stop_loss

    reward = float(rr["reward"])
    min_risk = reward / MAX_TP1_RISK_REWARD_RATIO
    long = is_long_direction(direction)
    t = tick if tick and tick > 0 else 0.0
    min_rr = MIN_RISK_REWARD_RATIO

    def _ratio_for_stop(candidate: float) -> float | None:
        probe = compute_risk_reward(entry, take_profit, candidate, direction)
        if probe is None:
            return None
        return float(probe["ratio"])

    def _pick_tick_aligned_stop(ideal_stop: float, *, round_down: bool) -> float | None:
        if not t:
            return ideal_stop
        scaled = ideal_stop / t
        aligned = math.floor(scaled + 1e-12) * t if round_down else math.ceil(scaled - 1e-12) * t
        return aligned

    if long is True:
        ideal_stop = entry - min_risk
        if ideal_stop >= entry:
            return None
        candidates: list[float] = [ideal_stop]
        if t:
            candidates.extend(
                s
                for s in (
                    _pick_tick_aligned_stop(ideal_stop, round_down=True),
                    _pick_tick_aligned_stop(ideal_stop, round_down=False),
                )
                if s is not None
            )
        best: float | None = None
        best_ratio: float | None = None
        for candidate in candidates:
            if candidate >= entry:
                continue
            cand_ratio = _ratio_for_stop(candidate)
            if cand_ratio is None:
                continue
            if cand_ratio < min_rr - 1e-9 or cand_ratio > MAX_TP1_RISK_REWARD_RATIO + 1e-9:
                continue
            if best_ratio is None or cand_ratio > best_ratio:
                best = candidate
                best_ratio = cand_ratio
        return best
    if long is False:
        ideal_stop = entry + min_risk
        if ideal_stop <= entry:
            return None
        candidates = [ideal_stop]
        if t:
            candidates.extend(
                s
                for s in (
                    _pick_tick_aligned_stop(ideal_stop, round_down=False),
                    _pick_tick_aligned_stop(ideal_stop, round_down=True),
                )
                if s is not None
            )
        best = None
        best_ratio = None
        for candidate in candidates:
            if candidate <= entry:
                continue
            cand_ratio = _ratio_for_stop(candidate)
            if cand_ratio is None:
                continue
            if cand_ratio < min_rr - 1e-9 or cand_ratio > MAX_TP1_RISK_REWARD_RATIO + 1e-9:
                continue
            if best_ratio is None or cand_ratio > best_ratio:
                best = candidate
                best_ratio = cand_ratio
        return best
    return None


def adjust_decision_stop_for_tp1_rr_cap(
    decision: dict[str, Any],
    *,
    kline_frame: Any = None,
    tick: float | None = None,
) -> bool:
    """Widen stop_loss_price in-place when TP1 RR exceeds the program cap."""
    if decision.get("order_type") not in ("限价单", "突破单", "市价单"):
        return False
    try:
        entry = float(decision["entry_price"])
        tp = float(decision["take_profit_price"])
        sl = float(decision["stop_loss_price"])
    except (TypeError, ValueError, KeyError):
        return False

    if tick is None and kline_frame is not None:
        from pa_agent.util.price_tick import infer_price_tick_from_frame

        tick = infer_price_tick_from_frame(kline_frame)

    new_sl = widen_stop_for_tp1_rr_cap(
        entry, tp, sl, decision.get("order_direction"), tick=tick
    )
    if new_sl is None or abs(new_sl - sl) < 1e-12:
        return False
    decision["stop_loss_price"] = new_sl
    return True


# 往返交易成本（手续费 + 滑点）占入场价的比例，按盈利、亏损两种出场分开算（2026-11-29 r2.4，
# 用户批准止盈改挂单）。OKX 永续普通费率 maker 0.02% / taker 0.05%，实测往返两档 0.07% / 0.10%：
#   盈利出场：限价入场 0.02% + 止盈限价挂单 0.02%；TP1 后剩下一半可能保本止损（市价），
#            挂单偶尔挂不上会退回市价止盈，再留余量 → 0.05%
#   亏损出场：限价入场 0.02% + 止损触发市价 0.05% + 滑点约 0.02% → 0.09%
# 方程：胜率×(回报 − 盈利成本) > 败率×(风险 + 亏损成本)。r2.4 之前两边都按 0.1% 扣（止盈也是市价）。
# 提示词（decision_stance 的信心标尺④与 10.3、prompt_assembler 的 10.3 与成本块、二元决策.txt 的 10.3）
# 写的是同样的两个数字，改这里要同步改提示词（有测试检查）。
COST_WIN_PCT = 0.0005
COST_LOSS_PCT = 0.0009
# 旧名字保留：等于亏损一侧的成本（最小止损的提示、旧调用方用它）。
ROUND_TRIP_COST_PCT = COST_LOSS_PCT
# 最小止损距离占入场价的比例（2026-11-29 r2.1）。往返成本约 0.1%，止损 0.3% 时成本约占 0.33R；
# 实测 r2 上线后被否的三单止损只有 0.05%–0.16%，成本是风险的 0.6–2.2 倍。
# 必须与 auto_trade_cycle.MIN_RISK_PCT 一致（顶层 tests/ 有测试检查）；提示词里的具体数字由
# prompt_assembler 按 K1 收盘价现算，不用模型自己算。
MIN_STOP_DISTANCE_PCT = 0.003
# 只有设置了这个环境变量，validate_order_trade_metrics 才按扣成本后的方程和最小止损距离校验。
# 线上启动器 run_pa_with_vault.py 会设为 1；GUI 与原项目测试不设，保持原来的毛方程。
EQUATION_COSTS_ENV = "PA_EQUATION_INCLUDE_COSTS"


def equation_costs_enabled() -> bool:
    """True when the trader equation should subtract round-trip costs."""
    return str(os.environ.get(EQUATION_COSTS_ENV, "")).strip().lower() in ("1", "true", "yes", "on")


def round_trip_cost(entry: object) -> float:
    """Round-trip trading cost in price units for one unit at *entry* (0 if invalid).

    This is the loss-side cost (stop exit); see trade_costs() for both sides."""
    try:
        e = float(entry)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(e) or e <= 0:
        return 0.0
    return e * ROUND_TRIP_COST_PCT


def trade_costs(entry: object) -> tuple[float, float]:
    """(win-side cost, loss-side cost) in price units at *entry*; (0, 0) if invalid."""
    loss = round_trip_cost(entry)
    if loss <= 0:
        return 0.0, 0.0
    return loss * COST_WIN_PCT / COST_LOSS_PCT, loss


def passes_trader_equation(
    win_rate_pct: float,
    risk: float,
    reward: float,
    cost: float = 0.0,
    cost_loss: float | None = None,
) -> bool:
    """Brooks equation net of costs: win_rate × (reward − cost) > (1 − win_rate) × (risk + cost_loss).

    *cost* is the round-trip cost of a winning trade and *cost_loss* that of a losing trade, in the
    same price units as risk/reward (cost_loss defaults to *cost*). The default 0 keeps the original
    gross equation for existing callers.
    """
    if risk <= 0 or reward <= 0:
        return False
    cost = max(0.0, float(cost or 0.0))
    cost_loss = cost if cost_loss is None else max(0.0, float(cost_loss or 0.0))
    net_reward = reward - cost
    if net_reward <= 0:
        return False
    p = max(0.0, min(100.0, float(win_rate_pct))) / 100.0
    return p * net_reward > (1.0 - p) * (risk + cost_loss)


def _parse_win_rate(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return max(0.0, min(100.0, float(str(value).strip())))
    except (TypeError, ValueError):
        return None


def _latest_closed_bar(kline_frame: Any) -> Any | None:
    """Return K1 (newest closed bar) from a snapshot frame."""
    bars = getattr(kline_frame, "bars", None) if kline_frame is not None else None
    if not bars:
        return None
    for bar in bars:
        if int(getattr(bar, "seq", 0) or 0) == 1 and bool(getattr(bar, "closed", True)):
            return bar
    for bar in bars:
        if bool(getattr(bar, "closed", True)):
            return bar
    return None


def validate_limit_order_k1_freshness(
    decision: dict[str, Any],
    kline_frame: Any,
    *,
    bar_analysis: dict[str, Any] | None = None,
) -> list[str]:
    """Reject stale limit orders that K1 has already traded through."""
    if decision.get("order_type") != "限价单":
        return []

    try:
        entry = float(decision.get("entry_price"))
        sl = float(decision.get("stop_loss_price"))
    except (TypeError, ValueError):
        return []

    bar = _latest_closed_bar(kline_frame)
    if bar is None:
        return []

    from pa_agent.util.price_tick import infer_price_tick_from_frame

    tick = infer_price_tick_from_frame(kline_frame) or 0.0
    k_high = float(bar.high)
    k_low = float(bar.low)
    k_close = float(bar.close)
    long = is_long_direction(decision.get("order_direction"))

    pending_planned = False
    if isinstance(bar_analysis, dict):
        entry_bar = bar_analysis.get("entry_bar")
        if isinstance(entry_bar, dict):
            freshness = str(entry_bar.get("freshness", "") or "").strip().lower()
            strength = str(entry_bar.get("strength", "") or "").strip().lower()
            pending_planned = (
                freshness == "pending"
                or strength == "not_triggered"
                or entry_bar.get("bar") is None
            )

    errors: list[str] = []
    if long is True:
        if pending_planned:
            # Planned buy limit: entry must stay below market close (waiting for dip).
            if k_close < entry - tick:
                errors.append(
                    f"limit long (planned): K1 close {k_close:.6g} is below entry {entry:.6g}; "
                    "reprice entry or 不下单"
                )
        else:
            if k_low <= entry + tick:
                errors.append(
                    f"limit long: K1 low {k_low:.6g} already touched/below entry {entry:.6g}; "
                    "pending buy limit is stale — use 市价单, reprice, or 不下单"
                )
            if k_close < entry - tick:
                errors.append(
                    f"limit long: K1 close {k_close:.6g} is below entry {entry:.6g}; "
                    "do not keep a buy limit above market without repricing"
                )
        if k_low <= sl + tick:
            errors.append(
                f"limit long: K1 low {k_low:.6g} already at/below stop {sl:.6g}; "
                "plan invalid — order_type=不下单"
            )
    elif long is False:
        if pending_planned:
            if k_close > entry + tick:
                errors.append(
                    f"limit short (planned): K1 close {k_close:.6g} is above entry {entry:.6g}; "
                    "reprice entry or 不下单"
                )
        else:
            if k_high >= entry - tick:
                errors.append(
                    f"limit short: K1 high {k_high:.6g} already reached/exceeded entry {entry:.6g}; "
                    "pending sell limit is stale — use 市价单, reprice, or 不下单"
                )
            if k_close > entry + tick:
                errors.append(
                    f"limit short: K1 close {k_close:.6g} is above entry {entry:.6g}; "
                    "do not keep a sell limit below market without repricing"
                )
        if k_high >= sl - tick:
            errors.append(
                f"limit short: K1 high {k_high:.6g} already at/above stop {sl:.6g}; "
                "plan invalid — order_type=不下单"
            )

    return errors


def validate_take_profit_2_geometry(
    decision: dict[str, Any],
    *, allow_single_target: bool = False,
) -> list[str]:
    """Ensure TP2 is beyond TP1 in the profit direction (no RR cap on TP2)."""
    entry = decision.get("entry_price")
    tp1 = decision.get("take_profit_price")
    tp2 = decision.get("take_profit_price_2")
    sl = decision.get("stop_loss_price")
    direction = decision.get("order_direction")

    # TP2 is optional at the model layer. When it is missing or not a finite
    # number but TP1 is valid, fill TP2 with TP1 so a valid single-target plan
    # is not rejected for a missing extension target.
    if not _finite_positive(tp2) and _finite_positive(tp1):
        decision["take_profit_price_2"] = tp1
        decision["target_2_source"] = "same_as_target_1_compatibility"
        tp2 = tp1
        allow_single_target = True

    try:
        e = float(entry)
        t1 = float(tp1)
        t2 = float(tp2)
        s = float(sl)
    except (TypeError, ValueError):
        return ["decision.take_profit_price_2: required finite number when placing an order"]

    long = is_long_direction(direction)
    if (allow_single_target and decision.get("target_2_source") == "same_as_target_1_compatibility"
            and t1 == t2 and ((long is True and s < e < t1) or (long is False and t1 < e < s))):
        return []
    if long is True:
        if not (s < e < t1 < t2):
            return [
                "decision.take_profit_price_2: long plan requires "
                "stop < entry < take_profit_price < take_profit_price_2"
            ]
    elif long is False:
        if not (t2 < t1 < e < s):
            return [
                "decision.take_profit_price_2: short plan requires "
                "take_profit_price_2 < take_profit_price < entry < stop"
            ]
    else:
        if t1 > e and t2 <= t1:
            return [
                "decision.take_profit_price_2: must be above take_profit_price for long geometry"
            ]
        if t1 < e and t2 >= t1:
            return [
                "decision.take_profit_price_2: must be below take_profit_price for short geometry"
            ]

    return []


def validate_order_trade_metrics(
    decision: dict[str, Any],
    *,
    decision_stance: str | None = None,
    kline_frame: Any = None,
    bar_analysis: dict[str, Any] | None = None,
    apply_rr_cap_adjustment: bool = True,
    allow_single_target: bool = False,
    tp1_rr_cap_override: float | None = None,
) -> list[str]:
    """Validate prices and expectancy. Only the fixed macro breakout can opt into 3R."""
    order_type = decision.get("order_type")
    if tp1_rr_cap_override is not None:
        if (tp1_rr_cap_override != 3.0 or apply_rr_cap_adjustment
                or decision.get("entry_profile") != "macro_trend_3r" or order_type != "突破单"
                or decision.get("take_profit_price_2") is not None
                or decision.get("take_profit_price_3") is not None
                or decision.get("runner") or decision.get("stop_stages") or decision.get("pullback")):
            return ["TP1 cap override requires a fixed-stop, single-target macro_trend_3r breakout at 3R"]
        prices = ("entry_price", "stop_loss_price", "take_profit_price")
        if not all(_finite_positive(decision.get(key)) for key in prices):
            return ["macro_trend_3r requires finite positive prices"]
        if decision.get("order_direction") not in ("做多", "做空"):
            return ["macro_trend_3r requires an explicit long or short direction"]
    if order_type not in ("限价单", "突破单", "市价单"):
        return []

    if apply_rr_cap_adjustment:
        adjust_decision_stop_for_tp1_rr_cap(decision, kline_frame=kline_frame)

    entry = decision.get("entry_price")
    tp = decision.get("take_profit_price")
    sl = decision.get("stop_loss_price")
    direction = decision.get("order_direction")
    rr = compute_risk_reward(entry, tp, sl, direction)
    if rr is None:
        return [
            "decision prices: entry/stop/target must form a valid long (sl<entry<tp) "
            "or short (tp<entry<sl) trade with positive risk and reward"
        ]

    errors: list[str] = []
    ratio = float(rr["ratio"])
    risk = float(rr["risk"])
    reward = float(rr["reward"])
    min_rr = min_risk_reward_ratio(decision_stance)

    # 留一点浮点余量：恰好 1:1 的计划会算出 0.99999999，原来会被误报“1.00:1 低于最低 1.00:1”。
    if ratio < min_rr - 1e-9:
        errors.append(
            f"decision prices: risk_reward {rr['ratio_text']} is below minimum "
            f"{min_rr:.2f}:1 for this stance; adjust take_profit/stop_loss or set "
            "order_type=不下单 with 10.3=否"
        )

    max_rr = max_risk_reward_ratio() if tp1_rr_cap_override is None else tp1_rr_cap_override
    if max_rr is not None and ratio > max_rr + 1e-9:
        errors.append(
            f"decision prices: risk_reward {rr['ratio_text']} exceeds maximum "
            f"{max_rr:.2f}:1 for TP1 after stop adjustment; set order_type=不下单 "
            "with 10.3=否"
        )

    costs_on = equation_costs_enabled()
    if costs_on:
        try:
            stop_pct = risk / float(entry)
        except (TypeError, ValueError, ZeroDivisionError):
            stop_pct = None
        if stop_pct is not None and stop_pct < MIN_STOP_DISTANCE_PCT - 1e-12:
            errors.append(
                f"decision prices: stop distance {stop_pct:.2%} of entry is below minimum "
                f"{MIN_STOP_DISTANCE_PCT:.2%} (round-trip cost ~{ROUND_TRIP_COST_PCT:.2%} would eat "
                f"{ROUND_TRIP_COST_PCT / stop_pct:.1f}R); use a structural stop at least "
                f"{MIN_STOP_DISTANCE_PCT:.2%} away or set order_type=不下单 with 10.3=否"
            )

    win_rate = _parse_win_rate(decision.get("estimated_win_rate"))
    cost, cost_loss = trade_costs(entry) if costs_on else (0.0, 0.0)
    if win_rate is None:
        errors.append(
            "decision.estimated_win_rate: required integer 0–100 when placing an order"
        )
    elif not passes_trader_equation(win_rate, risk, reward, cost, cost_loss):
        ev = win_rate / 100.0 * (reward - cost) - (1.0 - win_rate / 100.0) * (risk + cost_loss)
        cost_note = (
            f" after ~{COST_WIN_PCT:.2%}/{COST_LOSS_PCT:.2%} round-trip cost on win/loss "
            f"(cost={cost:.4g}/{cost_loss:.4g})"
            if cost_loss > 0 else ""
        )
        errors.append(
            f"decision prices: trader equation fails at {win_rate:.0f}% win rate{cost_note} "
            f"(risk={risk:.4g}, reward={reward:.4g}, expectancy≈{ev:.4g}); "
            "10.3 must be 否 and order_type=不下单 unless prices are fixed"
        )

    if kline_frame is not None:
        errors.extend(
            validate_limit_order_k1_freshness(
                decision, kline_frame, bar_analysis=bar_analysis
            )
        )

    if tp1_rr_cap_override is None:
        errors.extend(validate_take_profit_2_geometry(decision, allow_single_target=allow_single_target))

    return errors
