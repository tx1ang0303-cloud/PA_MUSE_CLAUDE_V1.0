"""Streaming semantics on completed 4h and hourly bars. No lookahead candidates."""

from dataclasses import dataclass
from math import ceil, floor

import numpy as np
import pandas as pd

from prepare import aggregate
from trend70_data import START


@dataclass(frozen=True)
class Signal:
    s: str
    m: str
    side: int
    kind: str
    rank: int
    drive: int
    t: int
    entry: float
    stop: float
    score: float

    @property
    def R(self):
        return self.side * (self.entry - self.stop)

    @property
    def key(self):
        return (self.t, self.s, self.kind, self.side)


def snap(price, tick, d):
    v = price / tick
    return round((ceil(v - 1e-7) if d == 1 else floor(v + 1e-7)) * tick, 12)


def drives(a, d):
    # Store both directions as upward in signed coordinates.
    high = a[:, 2] if d == 1 else -a[:, 3]
    low = a[:, 3] if d == 1 else -a[:, 2]
    o = d * a[:, 1]
    c = d * a[:, 4]
    w = high - low
    h = pd.Series(high)
    l = pd.Series(low)
    ceiling = h.rolling(20).max().shift().to_numpy()
    hh = h.rolling(3).max().shift().to_numpy()
    ll = l.rolling(3).min().shift().to_numpy()
    return np.flatnonzero(
        (hh > np.roll(hh, 3))
        & (ll > np.roll(ll, 3))
        & (w > 0)
        & (c > ceiling)
        & (c - o >= w * 0.5)
        & (high - c <= w * 0.25)
        & (a[:, 5] > 0)
    )


def hourly(raw):
    seg = raw[np.searchsorted(raw[:, 0], -(-int(raw[0, 0]) // 14400) * 14400) :]
    n = len(seg) // 4
    return aggregate(seg[: 4 * n].reshape(n, 4, 6)) if n else np.empty((0, 6))


def orders(s, x, ranks, raw):
    for block in np.split(raw, np.flatnonzero(np.diff(raw[:, 0]) != 900) + 1):
        if len(block) < 21 * 16:
            continue
        h = hourly(block)
        if len(h) < 84:
            continue
        k = aggregate(h[: len(h) // 4 * 4].reshape(-1, 4, 6))
        ema = pd.Series(h[:, 4]).ewm(span=20, adjust=False).mean().to_numpy()
        events = sorted((int(i), d) for d in (1, -1) for i in drives(k, d))
        for ix, (i, d) in enumerate(events):
            dt = int(k[i, 0]) + 14400
            j = (i + 1) * 4
            # At a replacement drive's close do not place a second order for the old one.
            end = min(len(h), j + 24)
            if ix + 1 < len(events):
                end = min(end, 4 * (events[ix + 1][0] + 1) - 1)
            yield from scan(s, x, ranks, k[i], dt, h, ema, j, end, d)


def scan(s, x, ranks, b, dt, h, ema, j, end, d):
    tick = float(x["tickSz"])

    def hi(r):
        return r[2] if d == 1 else -r[3]

    def lo(r):
        return r[3] if d == 1 else -r[2]

    peak = hi(b)
    origin = lo(b)
    body = (b[4] - b[1]) * d / (peak - origin)

    def plan(t, kind, top, bot):
        day = (t + 28800) // 86400 * 86400 - 28800
        rank = ranks.get((s, day), 999)
        if t < START or rank > 24:
            return
        e = snap(top * d, tick, d) + d * tick
        stop = snap(bot * d, tick, -d) - d * tick
        if min(e, stop) > 0 and d * (e - stop) >= 0.008 * e:
            yield Signal(
                s,
                x["market"],
                d,
                kind,
                rank,
                dt,
                t,
                round(e, 12),
                round(stop, 12),
                round(body + 1 / rank, 9),
            )

    yield from plan(dt, "B", peak, origin)
    count = 0
    armed = touch = False
    bottom = np.inf
    offered = set()
    for n in range(j, end):
        r = h[n]
        prev = h[n - 1]
        if lo(r) <= origin:
            return
        if hi(r) > peak:
            peak = hi(r)
            count = 0
            armed = touch = False
            bottom = np.inf
            continue
        bottom = min(bottom, lo(r))
        touch = touch or lo(r) <= d * ema[n]
        if hi(r) < hi(prev):
            armed = True
        elif hi(r) > hi(prev) and armed:
            count += 1
            armed = False
        close = r[4] * d
        stage = count + 1
        if (
            armed
            and stage in (1, 2)
            and stage not in offered
            and touch
            and r[5] > 0
            and close > d * r[1]
            and close >= 0.5 * (hi(r) + lo(r))
            and close >= d * ema[n]
        ):
            for sig in plan(int(r[0]) + 3600, "H" + str(stage), hi(r), bottom):
                offered.add(stage)
                yield sig
