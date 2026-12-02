"""Incremental range recognition for a single instrument and timeframe.

Feed closed bars oldest first. The checkpoint contains only confirmed swings,
box evidence and the last two bars. An edge touch is a completed swing within
the outer quarter. Two tests of each edge must alternate with the opposite
edge, and closes must have crossed the midpoint at least twice. Four interior
turns can seed a smaller candidate while the original box is still unconfirmed.
"""
from __future__ import annotations

from copy import deepcopy
import math


EDGE_FRACTION = 0.25


def _empty():
    return {"version": 1, "status": "candidate", "id": None,
            "low": None, "high": None, "last_ts": None, "buffer": [],
            "touches_high": 0, "touches_low": 0, "crossings": 0,
            "seed": None, "last_touch": None, "last_half": None,
            "tested_highs": [], "tested_lows": [], "interior": [],
            "outside": None, "reason": "等待一对交替的波段高低点"}


def _value(bar, key, default=None):
    return bar.get(key, default) if isinstance(bar, dict) else getattr(bar, key, default)


def _closed_swing(left, middle, right):
    # Use the final bar of a plateau. A two-sided outside pivot has no
    # observable intrabar order and supplies neither test.
    high = middle["h"] >= left["h"] and middle["h"] > right["h"]
    low = middle["l"] <= left["l"] and middle["l"] < right["l"]
    if high == low:
        return None
    return {"side": "high" if high else "low", "ts": middle["t"],
            "px": middle["h"] if high else middle["l"], "close": middle["c"]}


def _further(current, other):
    return (other["px"] >= current["px"] if current["side"] == "high"
            else other["px"] <= current["px"])


def _cross(state, close, epsilon):
    mid = (state["high"] + state["low"]) / 2
    if abs(close - mid) <= epsilon:
        return
    side = "high" if close > mid else "low"
    if state["last_half"] is not None and state["last_half"] != side:
        state["crossings"] += 1
    state["last_half"] = side


def _seed(state, swing, epsilon):
    first = state["seed"]
    if first is None or first["side"] == swing["side"]:
        if first is None or _further(first, swing):
            state["seed"] = swing
        return
    high, low = (first, swing) if first["side"] == "high" else (swing, first)
    if high["px"] - low["px"] <= epsilon:
        state["seed"] = swing
        return
    state.update(id=f"{first['ts']}-{swing['ts']}", high=high["px"], low=low["px"],
                 touches_high=1, touches_low=1, last_touch=swing["side"], seed=None,
                 tested_highs=[high["px"]], tested_lows=[low["px"]],
                 reason="已固定候选边界，等待两侧独立复测")
    _cross(state, first["close"], epsilon)
    _cross(state, swing["close"], epsilon)


def _restart_candidate(state):
    last_ts, buffer = state["last_ts"], state["buffer"]
    state.update(_empty(), last_ts=last_ts, buffer=buffer)


def _test_swing(state, swing, epsilon):
    side = swing["side"]
    width = state["high"] - state["low"]
    band = EDGE_FRACTION * width
    if abs(swing["px"] - state[side]) > band + epsilon:
        if state["status"] != "candidate":
            return
        turns = state["interior"]
        strictly_inside = state["low"] + band < swing["px"] < state["high"] - band
        if not strictly_inside:
            turns.clear()
        elif turns and turns[-1]["side"] == side:
            if _further(turns[-1], swing):
                turns[-1] = swing
        else:
            turns.append(swing)
            if len(turns) >= 4:
                first, second = turns[-2:]
                _restart_candidate(state)
                _seed(state, first, epsilon)
                _seed(state, second, epsilon)
        return
    state["interior"].clear()
    if state["last_touch"] == side:
        return
    state["last_touch"] = side
    state["touches_" + side] += 1
    tests = state["tested_highs" if side == "high" else "tested_lows"]
    tests[:] = [tests[-1], swing["px"]]


def _ready(state, epsilon):
    if min(state["touches_high"], state["touches_low"], state["crossings"]) < 2:
        return False
    highs, lows = state["tested_highs"], state["tested_lows"]
    dh, dl = highs[-1] - highs[-2], lows[-1] - lows[-2]
    if (dh > epsilon and dl > epsilon) or (dh < -epsilon and dl < -epsilon):
        state["reason"] = "高低点同时抬升或下移，等待停止单边推进"
        return False
    return True


def _observe(state, bar, epsilon):
    if state["status"] == "invalidated":
        _restart_candidate(state)
    previous = state["buffer"]
    swing = _closed_swing(*previous, bar) if len(previous) == 2 else None
    state["buffer"] = (previous + [bar])[-2:]
    state["last_ts"] = bar["t"]
    if state["id"] is None:
        if swing:
            _seed(state, swing, epsilon)
        if state["id"] is None:
            return
    close = bar["c"]
    outside = ("high" if close > state["high"] + epsilon else
               "low" if close < state["low"] - epsilon else None)
    if outside:
        if state["outside"] == outside:
            if state["status"] == "candidate":
                _restart_candidate(state)
                state["reason"] = "候选边界外连续同侧收盘，重新寻找结构"
            else:
                state.update(status="invalidated", reason="连续两根在同侧边界外收盘，原区间失效")
            state["buffer"] = [bar]
        else:
            state["outside"] = outside
            if state["status"] != "candidate":
                state.update(status="suspended", reason="收盘越过区间边界，等待回箱或突破跟进")
            else:
                state["reason"] = "候选区间出现越界收盘，等待确认"
        return
    was_outside = state["outside"] is not None
    state["outside"] = None
    if state["status"] == "suspended":
        state.update(status="confirmed", reason="越界后收回原区间，恢复确认")
    # Ignore the exterior pivot of a failed breakout. It must not provide a
    # new test or move a previously established boundary.
    if swing and not was_outside:
        _test_swing(state, swing, epsilon)
    if state["id"] is None:
        return
    _cross(state, close, epsilon)
    if state["status"] == "candidate" and _ready(state, epsilon):
        state.update(status="confirmed", reason="上下沿各经独立复测，收盘反复跨越中部")
        state["interior"].clear()


def update_structure(state, bars, *, tick=0.0):
    """Return a JSON-ready checkpoint after new, chronologically ordered bars.

    Replaying overlapping windows is idempotent. A forming bar can be supplied
    again at the same timestamp once closed. Invalid data raise ValueError.
    The caller owns persistence and time continuity across missing bars.
    """
    if state is not None and state.get("version") != 1:
        raise ValueError("unsupported range structure checkpoint")
    result = deepcopy(state) if state is not None else _empty()
    tick = float(tick or 0)
    if not math.isfinite(tick) or tick < 0:
        raise ValueError("tick must be finite and non-negative")
    previous_ts = None
    for item in bars:
        if not _value(item, "closed", True):
            continue
        ts = int(_value(item, "ts_open"))
        if previous_ts is not None and ts < previous_ts:
            raise ValueError("expected closed bars oldest first")
        previous_ts = ts
        if result["last_ts"] is not None and ts <= result["last_ts"]:
            continue
        h, low, close = (float(_value(item, key)) for key in ("high", "low", "close"))
        if not all(math.isfinite(x) for x in (h, low, close)) or not low <= close <= h:
            raise ValueError(f"invalid closed bar at {ts}")
        epsilon = max(tick * 1e-7, math.ulp(max(abs(close), abs(h), abs(low))))
        _observe(result, {"t": ts, "h": h, "l": low, "c": close}, epsilon)
    return result
