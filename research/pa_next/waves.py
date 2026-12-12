"""Historical hypotheses. Known observations stop at the signal close."""

from datetime import datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from allocation import quality
from archive import utc
from prepare import aggregate
from structure import Bar, plan, project, strong

BEGIN = utc("2026-02-01") // 1000
END = utc("2026-11-30") // 1000


@lru_cache
def sessions():
    # 2026 regular session proxy only. Equity-linked swaps are not shares.
    holidays = {
        "0101",
        "0119",
        "0216",
        "0403",
        "0525",
        "0619",
        "0703",
        "0907",
        "1126",
        "1225",
    }
    result = {}
    for n in range(365):
        day = datetime(
            2026, 1, 1, 9, 30, tzinfo=ZoneInfo("America/New_York")
        ) + timedelta(days=n)
        md = day.strftime("%m%d")
        if md in holidays or day.weekday() >= 5:
            continue
        a = int(day.timestamp())
        b = a + (210 if md in {"1127", "1224"} else 390) * 60
        for t in range(a, b, 900):
            result[t] = (b - 900, len(result))
    return result


def frames(raw, stock):
    if stock:
        hours = sessions()
        a = raw[[t in hours for t in raw[:, 0]]]
        seq = np.array([hours[t][1] for t in a[:, 0]])
        until = np.array([hours[t][0] for t in a[:, 0]])
    else:
        starts = np.flatnonzero(raw[:, 0] % 3600 == 0)
        starts = starts[starts + 3 < len(raw)]
        starts = starts[raw[starts + 3, 0] - raw[starts, 0] == 2700]
        z = raw[starts[:, None] + np.arange(4)]
        a = aggregate(z)
        seq = a[:, 0] // 3600
        until = np.zeros(len(a))
    df = pd.DataFrame(a, columns=["t", "o", "h", "l", "c", "v"])
    df["end"] = df.t.astype("int64") + (900 if stock else 3600)
    df["exit_by"] = until
    df["seq"] = seq
    return df


def signals(raw, sym, market, spec):
    stock = market == "stock"
    tick = float(spec["tickSz"])
    start = max(BEGIN, int(spec["listTime"]) // 1000)
    df = frames(raw, stock)
    h, l, c, o, end, seq = df.h, df.l, df.c, df.o, df.end, df.seq
    # 20 completed bars exclude the current signal for the channel.
    top = h.shift().rolling(20).max()
    base = l.shift().rolling(20).min()
    width = top - base
    avg = c.rolling(4).mean()
    efficiency = (c.shift() - c.shift(20)).abs() / c.diff().abs().shift().rolling(
        19
    ).sum()
    box = (efficiency <= 0.30) & (width > 3 * (h - l).shift().rolling(20).median())
    gap = ((o / c.shift() - 1).abs() > 0.30) | ((h / l - 1) > 0.30)
    valid = (
        (end >= start)
        & (end < END)
        & (seq - seq.shift(26) == 26)
        & (gap.rolling(27).sum() == 0)
        & (df.v > 0)
        & ~((h > top) & (l < base))
    )
    if stock:
        valid &= end + 900 < df.exit_by
    events = {}
    for d in (1, -1):
        edge = top if d == 1 else base
        behind = base if d == 1 else top
        tip = h if d == 1 else l
        wick = l if d == 1 else h
        firm = ((c - o) * d > 0) & ((tip - c) * d <= (h - l) / 3)
        failure = (
            valid
            & firm
            & box
            & ((wick - behind) * d < 0)
            & ((c - behind) * d > 0)
            & ((c - behind) * d <= width / 4)
        )
        for i in np.flatnonzero(failure):
            events.setdefault(i, []).append(
                (
                    "range_failure",
                    d,
                    float(wick[i]),
                    float(edge[i]),
                    i - 20,
                    i - 1,
                    float((edge[i] + behind[i]) / 2),
                )
            )
        impulse = (
            firm
            & ((c - edge) * d > 0)
            & ((avg - avg.shift(4)) * d > 0)
            & ((c - avg) * d > 0)
        )
        # Only the most recent impulse in the last six bars can be retested.
        latest = (
            pd.Series(np.arange(len(df)), dtype=float)
            .where(impulse)
            .shift()
            .ffill(limit=5)
        )
        used = set()
        for i in np.flatnonzero(valid & firm & latest.notna()):
            k = int(latest[i])
            if k in used:
                continue
            if (wick[i] - edge[k]) * d > 0:
                continue
            used.add(k)
            if (c[i] - edge[k]) * d <= 0 or (c[i] - avg[i]) * d <= 0:
                continue
            # A close through the level invalidates the breakout; ignore later attempts.
            if ((c.values[k + 1 : i] - edge[k]) * d < 0).any():
                continue
            pull = float(d * np.min(wick.values[k + 1 : i + 1] * d))
            if d * (pull - wick[k]) <= 0:
                continue
            extreme = float(d * np.max(tip.values[k : i + 1] * d))
            objective = extreme + tip[k] - wick[k]
            events.setdefault(i, []).append(
                ("H1" if d == 1 else "L1", d, pull, float(objective), k - 20, k, None)
            )
    result = []
    for i, items in sorted(events.items()):
        if len(items) != 1:
            continue
        name, d, anchor, target, left, right, mid = items[0]
        bar = Bar(int(end[i]), float(o[i]), float(h[i]), float(l[i]), float(c[i]), True)
        if not bar.valid() or not strong(bar, d):
            raise ValueError("invalid signal")
        p, _ = plan(
            sym,
            market,
            bar,
            tick,
            name,
            d,
            anchor,
            target,
            int(df.exit_by[i]) if stock else None,
            0.0014,
            (int(end[left]), int(end[right]), bar.end),
        )
        if p is None or not quality(p):
            continue
        half = project(
            mid if mid is not None else (p.entry + p.target) / 2, tick, d == 1
        )
        if (
            d * (half - p.entry) > 0.0014 * (half + p.entry)
            and d * (p.target - half) > 0
        ):
            result.append((p, half))
    return result
