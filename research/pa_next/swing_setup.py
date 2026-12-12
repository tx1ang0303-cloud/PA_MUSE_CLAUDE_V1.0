"""Causal PA swing retests. Long and short use the same signed geometry."""

from dataclasses import dataclass

import numpy as np

from allocation import quality
from archive import utc
from structure import Plan, project
from waves import frames


@dataclass(frozen=True)
class Geometry:
    plan: Plan
    kind: str
    protocol: str
    first: float
    pivot_level: float
    sweep: bool


def dates(year):
    if year not in (2025, 2026):
        raise ValueError("unsupported calendar")
    return (
        utc(f"{year}-02-01") // 1000,
        utc(f"{year}-" + ("12-28" if year == 2025 else "11-27")) // 1000,
    )


def pivot_stream(h, l):
    # Index i has just closed. A pivot at i-2 only becomes knowable at i.
    hh = np.lib.stride_tricks.sliding_window_view(h, 5)
    ll = np.lib.stride_tricks.sliding_window_view(l, 5)
    mask = [0, 1, 3, 4]
    top = hh[:, 2] > hh[:, mask].max(axis=1)
    bottom = ll[:, 2] < ll[:, mask].min(axis=1)
    return [(i + 4, 1 if top[i] else -1, i + 2) for i in np.flatnonzero(top ^ bottom)]


def plan_pair(symbol, market, spec, year, raw):
    stock = market == "stock"
    if stock and year != 2026:
        raise ValueError("calendar")
    tick = float(spec["tickSz"])
    begin, end = dates(year)
    start = max(begin, int(spec["listTime"]) // 1000)
    df = frames(raw, stock)
    if len(df) < 50:
        return []
    o, h, l, c, v, t, deadline, seq = [
        df[k].to_numpy() for k in ("o", "h", "l", "c", "v", "end", "exit_by", "seq")
    ]
    spread = h - l
    typical = (df.h - df.l).rolling(20).median().to_numpy()
    gap = (
        np.flatnonzero(
            (np.diff(seq) != 1)
            | (abs(o[1:] / c[:-1] - 1) > 0.30)
            | (h[1:] / l[1:] > 1.30)
        )
        + 1
    )
    bad = set(gap.tolist())
    pivots = {i: (d, j) for i, d, j in pivot_stream(h, l)}
    stack = []
    since = 0
    used = set()
    result = []
    for i in range(len(df)):
        if i in bad:
            since = i
            stack = []
        if i in pivots and i >= since + 4:
            d, k = pivots[i]
            edge = h if d == 1 else l
            if stack and stack[-1][0] == d:
                if d * (edge[k] - edge[stack[-1][1]]) >= 0:
                    stack[-1] = (d, k)
            else:
                stack.append((d, k))
        if len(stack) < 4 or i - since < 48 or not start <= t[i] < end or v[i] <= 0:
            continue
        d, k = stack[-1]
        if k in used or i - k > 12 or (stock and t[i] + 900 >= deadline[i]):
            continue
        if d * (c[i] - o[i]) <= 0:
            continue
        highs, lows = (h, l) if d == 1 else (l, h)
        if d * (highs[i] - c[i]) > spread[i] / 3:
            continue
        a, b, j = (x[1] for x in stack[-4:-1])
        if i - a > 80:
            continue
        old = highs[b]
        tip = highs[k]
        base = lows[j]
        if d * (tip - old) <= 0 or d * (old - base) <= 0:
            continue
        if d * (c[i] - old) <= 0 or d * (c[i] - tip) >= 0:
            continue
        above = (c[j + 1 : i] - old) * d > 0
        if not np.any(above[1:] & above[:-1]):
            continue
        if np.any((highs[k + 1 : i + 1] - tip) * d >= 0):
            continue
        pull = d * np.min(d * lows[k + 1 : i + 1])
        if d * (pull - base) <= 0 or d * (pull - old) > 0.25 * typical[i - 1]:
            continue
        used.add(k)
        stop = project(float(pull), tick, d == -1, -d)
        target = project(float(tip + (tip - base) * 0.5), tick, d == -1)
        half = project(float(tip), tick, d == -1)
        sweep = bool((base - lows[a]) * d <= 0)
        label = "H1" if d == 1 else "L1"
        stamp = int(t[i])
        for kind in ("limit", "stop"):
            if kind == "limit":
                entry = project(float(c[i] - d * spread[i] / 3), tick, d == -1)
            else:
                entry = project(float(highs[i]), tick, d == 1, d)
            risk = d * (entry - stop)
            if (
                risk < 4 * 0.0007 * (entry + stop)
                or d * (half - entry) <= 0.0014 * (entry + half)
                or d * (target - half) <= 0
            ):
                continue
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
                int(deadline[i]) if stock else None,
                stamp,
                int(t[j]),
                int(t[k]),
                int(t[k + 2]),
            )
            if quality(p) > 0:
                result.append(Geometry(p, kind, "retest-v1", half, float(old), sweep))
    return result
