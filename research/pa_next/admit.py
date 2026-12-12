"""Closed-bar PA decisions. Input is explicitly truncated at the decision time."""

import json
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np

from allocation import SplitPlan, money, quality
from archive import HERE, utc
from edge_study import clock
from liquid_study import Delay, limit
from payoff_study import ranking
from safety import exposure
from verify_minute import require

CASES = ("summer", "winter", "spring", "july", "2024", "2025", "whole", "recent")
NEW = ("spring", "july", "recent")
POOLS = ("pooled", "volume", "cost", "shallow", "liquid", "focus", "breadth")
RULES = ("reserve", "cut", "staged")
CAP = 90.0


@lru_cache(None)
def dates(case):
    if case not in NEW:
        return clock(case)
    spans = json.loads((HERE / "admit_dates.json").read_text())[case]
    return (
        case,
        min(utc(x) for x, y in spans.values()) // 1000,
        max(utc(y) for x, y in spans.values()) // 1000,
    )


@dataclass(frozen=True)
class Entry:
    key: str
    signal: int
    capacity: float
    depth: float
    normal_range: float
    gross_room: float
    friction: float
    volume: bool
    cost: bool
    shallow: bool
    aligned: bool

    def allow(self, pool):
        if pool not in POOLS:
            raise ValueError("bad pool")
        if not self.capacity > 0:
            return False
        if pool == "pooled":
            return True
        if pool == "volume":
            return self.volume
        if pool == "cost":
            return self.cost
        if pool == "shallow":
            return self.shallow
        if pool == "liquid":
            return self.volume and self.shallow
        return (
            self.volume
            and self.shallow
            and self.cost
            and (pool == "focus" or self.aligned)
        )

    def export(self):
        return {**asdict(self), **{"ok_" + k: int(self.allow(k)) for k in POOLS}}


def evidence(p, candles, cap, state):
    if (
        type(p) is not SplitPlan
        or p.gate is not True
        or not quality(p)
        or not np.isfinite(cap)
        or cap < 0
        or (state is not None and (type(state) is not int or state not in (-1, 0, 1)))
    ):
        raise ValueError("bad decision inputs")
    t = candles[:, 0]
    anchor, j = t.searchsorted((p.extreme_end, p.end))
    if not (
        anchor >= 19
        and 1 <= j - anchor <= 8
        and j == len(t) - 1
        and t[anchor] == p.extreme_end
        and t[j] == p.end
    ):
        raise ValueError("incomplete or future frame")
    window = candles[anchor - 19 : j + 1]
    if (
        not np.isfinite(window).all()
        or not (np.diff(window[:, 0]) > 0).all()
        or not (np.diff(window[:, 6]) == 1).all()
        or not (window[:, 5] > 0).all()
    ):
        raise ValueError("invalid prefix")
    d = p.side
    trend = window[:20]
    top, bottom = (2, 3) if d == 1 else (3, 2)
    distance = money(d * trend[-1, top]) - money(min(d * window[20:, bottom]))
    tr = sum(
        money(max(h, c)) - money(min(l, c))
        for h, l, c in zip(trend[1:, 2], trend[1:, 3], trend[:-1, 4], strict=True)
    )
    trigger = money(p.entry)
    first = money(p.partial)
    movement = d * (first - trigger)
    allowance = money("0.0005") * trigger
    cost = allowance + money("0.0019") * (trigger + d * allowance + first)
    if min(distance, tr, movement, cost) <= 0:
        raise ValueError("invalid room")
    market, sign = exposure(p.market, p.symbol, d)
    return Entry(
        p.key,
        p.end,
        cap,
        float(distance),
        float(tr / 19),
        float(movement),
        float(cost),
        bool(cap >= CAP),
        movement >= 4 * cost,
        distance * 19 < 2 * tr,
        market == p.market and sign == state,
    )


def grade(src, rows):
    result = {}
    with np.load(src / "frames.npz") as z:
        frames = dict(z)
    for r in rows:
        p = ranking(r, "floor")
        a = frames[r["period"] + "_" + p.symbol]
        decision = evidence(
            p,
            a[: a[:, 0].searchsorted(p.end, side="right")],
            float(r["volume_cap"]),
            int(r["state"]) if r["state"] else None,
        )
        require(p.key not in result)
        result[p.key] = decision
    return result


def selector(decisions):
    def select(r, case, pool):
        y, start, end = dates(case)
        return (
            r["period"] == y
            and start <= int(r["end"]) < end
            and decisions[r["key"]].allow(pool)
        )

    return select


class CheckCapacity(Delay):
    """A stale capacity verdict is not enough to open an order after a cancellation."""

    def cap(self, p, at, ceiling):
        current = limit(self.windows[p.key], at)
        return 0.0 if current < CAP else min(super().cap(p, at, ceiling), current)
