"""Breadth counts from only confirmed bars and the original market population."""

from collections import defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal

import numpy as np

from channel import period
from safety import exposure

EXCLUDED = frozenset({"SQQQ", "TQQQ", "SOXL", "SOXS"})
POLICIES = ("reference", "filter", "static", "dynamic", "primary")
SUPPLEMENT = "neutral"


@dataclass(frozen=True)
class Context:
    stamp: int
    market: str
    count: int
    above: int
    below: int
    advancing: int
    declining: int

    def state(self):
        n = self.count
        if (
            self.market not in ("stock", "crypto")
            or type(self.stamp) is not int
            or self.stamp <= 0
            or any(
                type(a) is not int or a < 0
                for a in (n, self.above, self.below, self.advancing, self.declining)
            )
            or self.above + self.below > n
            or self.advancing + self.declining > n
        ):
            raise ValueError("invalid breadth")
        if n < 12:
            return None
        if self.above * 3 >= 2 * n and self.advancing * 2 > n:
            return 1
        if self.below * 3 >= 2 * n and self.declining * 2 > n:
            return -1
        return 0

    def export(self):
        return dict(asdict(self), state=self.state())


def votes(raw, symbol, market):
    if symbol in EXCLUDED:
        return
    stock = market == "stock"
    window = 13 if stock else 18
    df = period(raw, stock)
    if len(df) <= window:
        return
    top = df.h.shift(1).rolling(window).max()
    bottom = df.l.shift(1).rolling(window).min()
    mid = (top + bottom) / 2
    active = (
        (df.seq - df.seq.shift(window) == window)
        & (df.v > 0)
        & (df.v.shift(4) > 0)
        & (top > bottom)
    )
    change = df.c - df.c.shift(4)
    place = (df.c - mid).to_numpy()
    near = np.abs(place) <= 4 * np.spacing(mid.fillna(1.0).to_numpy())
    for i in np.flatnonzero(active):
        sign = int(np.sign(place[i]))
        if near[i]:
            residual = (
                2 * Decimal(str(df.c[i]))
                - Decimal(str(top[i]))
                - Decimal(str(bottom[i]))
            )
            sign = int(residual > 0) - int(residual < 0)
        yield int(df.end[i]), sign, int(np.sign(change[i]))


def contexts(items, *, start=None, stop=None):
    combined = defaultdict(list)
    seen = set()
    for s, m, held, raw in items:
        if held is not False or s in EXCLUDED:
            continue
        for t, place, move in votes(raw, s, m):
            if (start is not None and t < start) or (stop is not None and t >= stop):
                continue
            if (s, t) in seen:
                raise ValueError("duplicate breadth record")
            seen.add((s, t))
            combined[(t, m)].append((place, move))
    return {
        (t, m): Context(
            t,
            m,
            len(v),
            sum(a > 0 for a, _ in v),
            sum(a < 0 for a, _ in v),
            sum(b > 0 for _, b in v),
            sum(b < 0 for _, b in v),
        )
        for (t, m), v in sorted(combined.items())
    }


def limit(policy, side, state):
    if (
        policy not in (*POLICIES, SUPPLEMENT)
        or type(side) is not int
        or side not in (-1, 1)
    ):
        raise ValueError("policy or side")
    if policy == "reference":
        return 5
    if policy == "static":
        return 2
    if state is None:
        return 0
    if type(state) is not int or state not in (-1, 0, 1):
        raise ValueError("unknown state")
    if policy == SUPPLEMENT:
        return 2 if state == 0 else 5
    if policy in ("filter", "primary") and side * state < 0:
        return 0
    if policy in ("dynamic", "primary") and side * state <= 0:
        return 2
    return 5


def limits(seq, lookup, policy):
    result = {}
    for p in seq:
        market, d = exposure(p.market, p.symbol, p.side)
        b = lookup.get((p.end, market))
        if b is not None and (b.stamp != p.end or b.market != p.market):
            raise ValueError("context not contemporaneous")
        result[(p.end, market, d)] = limit(policy, d, b.state() if b else None)
    return result
