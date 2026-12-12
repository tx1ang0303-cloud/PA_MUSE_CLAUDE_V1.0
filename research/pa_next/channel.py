"""Causal higher-timeframe PA breakout and failed-breakout hypotheses."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from allocation import quality
from archive import utc
from prepare import aggregate
from structure import Plan, project
from waves import sessions

DAY = 86400
WEEK = 7 * DAY
ANCHOR = utc("2024-01-01") // 1000


def monday(t):
    return ANCHOR + (t - ANCHOR) // WEEK * WEEK


def span(year):
    if year not in (2024, 2025, 2026):
        raise ValueError("history not supported")
    a = "08-01" if year == 2024 else "01-01"
    b = "11-27" if year == 2026 else "12-28"
    return utc(f"{year}-{a}") // 1000, utc(f"{year}-{b}") // 1000


def period(raw, stock):
    count = 2 if stock else 16
    width = count * 900
    if stock:
        schedule = sessions()
        raw = raw[[t in schedule for t in raw[:, 0]]]
    starts = np.flatnonzero(raw[:, 0] % width == 0)
    starts = starts[starts + count <= len(raw)]
    starts = starts[raw[starts + count - 1, 0] - raw[starts, 0] == width - 900]
    z = aggregate(raw[starts[:, None] + np.arange(count)])
    t = z[:, 0].astype("int64")
    if stock:
        seq = np.array([schedule[x][1] // 2 for x in t])
        end = np.array([schedule[x][0] for x in t])
    else:
        seq = t // width
        end = np.zeros(len(t), dtype="int64")
    df = pd.DataFrame(z, columns=["t", "o", "h", "l", "c", "v"])
    df["end"] = t + width
    df["seq"] = seq
    df["deadline"] = end
    return df


@dataclass(frozen=True)
class Setup:
    plan: Plan
    family: str
    partial: float
    edge: float
    origin: float
    top: float
    bottom: float


def plans(raw, symbol, market, spec, year, *, research_end=None):
    stock = market == "stock"
    if stock and year != 2026:
        raise ValueError("stock calendar")
    df = period(raw, stock)
    n = 13 if stock else 18
    if len(df) < n + 2:
        return []
    tick = float(spec["tickSz"])
    start, end = span(year)
    if research_end is not None:
        if (
            year != 2026
            or type(research_end) is not int
            or not end <= research_end <= utc("2026-12-09") // 1000
        ):
            raise ValueError("invalid calendar extension")
        end = research_end
    start = max(start, int(spec["listTime"]) // 1000)
    o, h, l, c, v, t = df.o, df.h, df.l, df.c, df.v, df.end
    # The excursion is i-1. The original channel ends at i-2.
    top = h.shift(2).rolling(n).max()
    low = l.shift(2).rolling(n).min()
    bull = h.shift(1) > top
    bear = l.shift(1) < low
    jump = ((o / c.shift(1) - 1).abs() > 0.30) | (h / l > 1.30)
    ok = (
        (t >= start)
        & (t < end)
        & (df.seq - df.seq.shift(n + 1) == n + 1)
        & (jump.rolling(n + 2).sum() == 0)
        & (v > 0)
        & (v.shift(1) > 0)
        & (top > low)
        & (bull ^ bear)
    )
    if stock:
        ok &= t + 3600 <= df.deadline
    result = []
    last = {}
    for i in np.flatnonzero(ok):
        side = 1 if bull[i] else -1
        upper, lower = float(top[i]), float(low[i])
        edge = upper if side == 1 else lower
        origin = lower if side == 1 else upper
        sustained = side * (c[i - 1] - edge) > 0 and side * (c[i] - edge) > 0
        failed = side * (c[i] - edge) < 0 and side * (c[i] - origin) > 0
        if not sustained and not failed:
            continue
        d = side if sustained else -side
        if d * (c[i] - o[i]) <= 0 or d * (c[i] - c[i - 1]) <= 0:
            continue
        if d * ((h[i] if d == 1 else l[i]) - c[i]) > (h[i] - l[i]) / 3:
            continue
        stamp = int(t[i])
        # No repeated entry on a running break until price has tested the level again.
        if side in last:
            prev, level = last[side]
            if (
                i - prev <= n
                and not ((c.values[prev + 1 : i] - level) * side <= 0).any()
            ):
                continue
        last[side] = (i, edge)
        entry = project(float(c[i]), tick, d == 1, d)
        if sustained:
            anchor = min(l[i], edge) if d == 1 else max(h[i], edge)
            half = edge + d * (upper - lower) * 0.5
            goal = edge + d * (upper - lower)
        else:
            anchor = min(l[i - 1], l[i]) if d == 1 else max(h[i - 1], h[i])
            half = (upper + lower) * 0.5
            goal = origin
        stop = project(float(anchor), tick, d == -1, -d)
        target = project(float(goal), tick, d == -1)
        first = project(float(half), tick, d == -1)
        if d * (entry - stop) < 10 * 0.0007 * (entry + stop):
            continue
        if (
            d * (first - entry) <= 0.0014 * (entry + first) + entry * 0.0005
            or d * (target - first) <= 0
        ):
            continue
        label = ("H1" if d == 1 else "L1") if sustained else "range_failure"
        family = "follow" if sustained else "failure"
        key = f"pa1/{market}/{symbol}/{stamp}/{label}/{d}"
        p = Plan(
            key,
            symbol,
            market,
            label,
            d,
            stamp,
            stamp + 900,
            entry,
            stop,
            target,
            int(df.deadline[i]) if stock else None,
            stamp,
            int(t[i - n - 1]),
            int(t[i - 1]),
            stamp,
        )
        if quality(p) > 0:
            result.append(Setup(p, family, first, edge, origin, upper, lower))
    return result


def opening(raw, symbol, spec):
    """Secondary stock hypothesis. Only previous close and the completed first 15m bar."""
    lower, upper = span(2026)
    lower = max(lower, int(spec["listTime"]) // 1000)
    tick = float(spec["tickSz"])
    schedule = sessions()
    times = sorted(schedule)
    at = {int(bar[0]): bar for bar in raw}
    orders = []
    for i, t in enumerate(times):
        if not i or times[i - 1] + 900 == t or not lower <= t + 900 < upper:
            continue
        if t not in at or times[i - 1] not in at:
            continue
        prior = at[times[i - 1]]
        _, o, h, l, c, v = at[t]
        width = h - l
        gap = o / prior[4] - 1
        if (
            v <= 0
            or prior[5] <= 0
            or not 0.005 <= abs(gap) <= 0.30
            or width <= 0
            or h / l > 1.30
            or abs(c - o) < width * 0.5
        ):
            continue
        d = 1 if c > o else -1
        edge, anchor = (h, l) if d == 1 else (l, h)
        if d * (edge - c) > width / 3:
            continue
        if width < 0.007 * (h + l):
            continue
        family = "follow" if d * gap > 0 else "failure"
        tag = ("H1" if d == 1 else "L1") if family == "follow" else "range_failure"
        stamp = t + 900
        entry = project(float(edge), tick, d == 1, d)
        stop = project(float(anchor), tick, d == -1, -d)
        first = project(float(edge + d * width), tick, d == -1)
        goal = project(float(edge + 2 * d * width), tick, d == -1)
        key = f"pa1/stock/{symbol}/{stamp}/{tag}/{d}"
        p = Plan(
            key,
            symbol,
            "stock",
            tag,
            d,
            stamp,
            stamp + 900,
            entry,
            stop,
            goal,
            schedule[t][0],
            stamp,
            times[i - 1] + 900,
            stamp,
            stamp,
        )
        if (
            quality(p) > 0
            and d * (first - entry) > 0.0014 * (entry + first) + 0.0005 * entry
            and d * (goal - first) > 0
        ):
            orders.append(
                Setup(
                    p, family, first, float(edge), float(prior[4]), float(h), float(l)
                )
            )
    return orders
