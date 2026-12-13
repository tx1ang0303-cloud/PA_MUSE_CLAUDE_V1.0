"""PA23. Causal trend-pullback setups. An attempt is armed, never assumed filled."""

from dataclasses import asdict

import numpy as np

from allocation import SplitPlan, money, quality
from archive import utc
from channel import span
from structure import project
from waves import sessions

# Closed bars from channel.period. Numeric columns, no reference to outcome tables.
COLUMNS = ["end", "o", "h", "l", "c", "v", "seq", "deadline"]


def anchors(b, side):
    t, o, h, l, c, v, seq, end = b.T
    high, low = (h, l) if side == 1 else (-l, -h)
    if len(b) < 20:
        return []
    w = np.lib.stride_tricks.sliding_window_view
    extremes = w(high, 20)
    troughs = w(low, 20)
    jumps = (h / l > 1.3) | (v <= 0)
    jumps[1:] |= np.abs(o[1:] / c[:-1] - 1) > 0.30
    ok = (
        (side * c[19:] > extremes[:, :-1].max(axis=1))
        & (troughs[:, 10:].min(axis=1) > troughs[:, :10].min(axis=1))
        & (seq[19:] - seq[:-19] == 19)
        & ~w(jumps, 20).any(axis=1)
    )
    return np.flatnonzero(ok) + 19


def attempts(b, k, side):
    """Mirror the whole path before counting. Never look inside a bar for a turn."""
    t, o, h, l, c, v, seq, end = b.T
    hi, lo = (h, l) if side == 1 else (-l, -h)
    peak = hi[k]
    base = lo[k - 19 : k + 1].min()
    first = 0
    rise = 0
    paused = False
    for j in range(k + 1, min(len(b), k + 9)):
        if (
            seq[j] != seq[j - 1] + 1
            or end[j] != end[k]
            or hi[j] >= peak
            or lo[j] <= base
            or v[j] <= 0
            or h[j] / l[j] > 1.3
            or abs(o[j] / c[j - 1] - 1) > 0.30
        ):
            break
        if hi[j] > hi[j - 1]:
            # A new attempt without a clean first pullback or on an outside bar is ambiguous.
            if not first or lo[j] < lo[j - 1] or paused:
                break
            if not rise:
                rise = j
            continue
        if rise and hi[j] < hi[j - 1]:
            paused = True
        if hi[j] == hi[j - 1] or lo[j] >= lo[j - 1]:
            continue
        if not first:
            first = j
            yield j, 1, 0, 0, 0, False
        elif rise:
            bottom = k + 1 + int(np.argmin(lo[k + 1 : rise]))
            rebound = rise + int(np.argmax(hi[rise:j]))
            b_low = lo[rebound + 1 : j + 1].min()
            opp = (side * (c[j - 2 : j + 1] - o[j - 2 : j + 1]) < 0).all()
            abc = (
                2 * (money(peak) - money(min(lo[bottom], b_low)))
                <= money(peak) - money(base)
                and 3 * (money(hi[rebound]) - money(b_low))
                >= money(peak) - money(lo[bottom])
                and 2 * money(side * c[j]) >= money(hi[j]) + money(lo[j])
                and not opp
            )
            yield j, 2, rise, bottom, rebound, bool(abc)
            break


def scan(b, s, market, spec, year):
    if (
        market not in ("crypto", "stock")
        or year
        not in (
            2024,
            2025,
            2026,
            "summer",
            "winter",
            "spring",
            "july",
            "recent",
            "aug24",
            "dec24",
            "jan25",
            "dec25",
            "jan26",
            "historic",
            "bridge",
        )
        or (market == "stock" and year not in (2026, "recent"))
    ):
        raise ValueError("unsupported calendar")
    if b.ndim != 2 or b.shape[1] != 8 or not np.isfinite(b).all():
        raise ValueError("bad bars")
    t, o, h, l, c, v, seq, end = b.T
    if (
        np.any(l <= 0)
        or np.any(l > np.minimum(o, c))
        or np.any(h < np.maximum(o, c))
        or np.any(v < 0)
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(seq) <= 0)
        or np.any(t % 900)
        or np.any(end % 900)
        or np.any((end > 0) != (market == "stock"))
    ):
        raise ValueError("invalid candle or clock")
    if market == "stock":
        schedule = sessions()
        if any(
            at % 1800
            or at - 1800 not in schedule
            or schedule[at - 1800][0] != cutoff
            or schedule[at - 1800][1] // 2 != n
            for at, n, cutoff in zip(t, seq, end)
        ):
            raise ValueError("invalid session")
    elif np.any(t % 14400) or np.any(seq != t // 14400 - 1) or np.any(end != 0):
        raise ValueError("invalid interval")
    if isinstance(year, str):
        import json

        from archive import HERE

        if year == "historic":
            begin, until = json.loads((HERE / "entry_protocol.json").read_text())["new"]
        elif year == "bridge":
            begin, until = "2023-07-01", "2024-06-28"
        elif year in ("summer", "winter"):
            begin, until = json.loads((HERE / "edge_calendars.json").read_text())[year]
        elif year in ("aug24", "dec24", "jan25", "dec25", "jan26"):
            begin, until = json.loads((HERE / "chain_protocol.json").read_text())[
                "bridges"
            ][year]
        else:
            begin, until = json.loads((HERE / "admit_dates.json").read_text())[year][
                market
            ]
        cut = utc(until) // 1000
    else:
        begin = "2024-09-01" if year == 2024 else f"{year}-02-01"
        cut = span(year)[1]
    start = max(utc(begin) // 1000, int(spec["listTime"]) // 1000)
    tick = float(spec["tickSz"])
    if not np.isfinite(tick) or tick <= 0:
        raise ValueError("invalid tick")
    for d in (1, -1):
        upper, lower = (h, l) if d == 1 else (l, h)
        for k in anchors(b, d):
            for j, count, first, low, turn, abc in attempts(b, k, d):
                at = int(t[j])
                if not start <= at < cut or (end[j] and at + 3600 > end[j]):
                    continue
                peak = float(upper[k])
                trough = float(
                    min(lower[k + 1 : j + 1]) if d == 1 else max(lower[k + 1 : j + 1])
                )
                entry = project(float(upper[j]), tick, d == 1, d)
                sl = project(trough, tick, d == -1, -d)
                partial = project(peak, tick, d == -1)
                target = project(2 * money(peak) - money(trough), tick, d == -1)
                if d * (money(entry) - money(sl)) < money("0.0042") * (
                    money(entry) + money(sl)
                ):
                    continue
                label = ("H" if d == 1 else "L") + str(count)
                key = f"pa1/{market}/{s}/{at}/{label}/{d}"
                p = SplitPlan(
                    key,
                    s,
                    market,
                    label,
                    d,
                    at,
                    at + 900,
                    entry,
                    sl,
                    target,
                    int(end[j]) or None,
                    at,
                    int(t[k - 19]),
                    int(t[k]),
                    at,
                    partial,
                    True,
                )
                if not quality(p):
                    continue
                row = asdict(p)
                del row["gate"]
                yield dict(
                    **row,
                    period=str(year),
                    family="first" if count == 1 else "second",
                    edge=peak,
                    trough=trough,
                    attempt=int(t[first]) if first else 0,
                    leg_a=int(t[low]) if low else 0,
                    leg_b=int(t[turn]) if turn else 0,
                    abc=int(abc),
                    quality=quality(p),
                )
