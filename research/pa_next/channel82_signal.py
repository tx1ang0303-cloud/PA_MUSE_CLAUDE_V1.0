"""PA82 closed 4h channel geometry. This module never sees a trade outcome."""

import hashlib
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np

from prepare import aggregate
from scale81_size import check as anchor
from value75_signals import highs
from verify_minute import require
from wave71_rank import FOUR

ARMS = ("guard", "stair", "wick", "slow", "protect", "opposite")
UNIT = 10**12


def check():
    anchor()
    text = Path(__file__).with_name("channel82_protocol.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(text.encode()).hexdigest()
        == "d5532bf73b95f22c3e251041cd6100a1299fd1e5e487dbfae2f52eecb2758731"
    )


@dataclass(frozen=True)
class Channel:
    status: str
    first: int = -1
    second: int = -1
    a: float = 0.0
    b: float = 0.0
    edge: float = 0.0
    close: float = 0.0
    line: float = 0.0
    shrinking: bool = False
    wick: bool = False
    slow: bool = False

    def admit(self, arm):
        require(arm in ARMS)
        if self.status != "known":
            return True
        warning = self.wick or self.slow
        return {
            "guard": True,
            "stair": not self.shrinking,
            "wick": not self.wick,
            "slow": not self.slow,
            "protect": not warning,
            "opposite": warning,
        }[arm]


def price(v):
    return round(Decimal(str(float(v))) * UNIT)


def channel(i, j, first, second, extreme, close, d):
    require(d in (1, -1) and 0 <= i < j <= 16)
    a, b, h, c = [d * price(v) for v in (first, second, extreme, close)]
    require(a < b < h and b < c <= h)
    width = j - i
    projection = (b - a) * (18 - j)
    wick = (h - b) * width > projection >= (c - b) * width
    shrinking = h - b < b - a
    slow = shrinking and (c - b) * width <= projection
    return Channel(
        "known",
        int(i),
        int(j),
        float(first),
        float(second),
        float(extreme),
        float(close),
        float(d * (b + projection / width) / UNIT),
        bool(shrinking),
        bool(wick),
        bool(slow),
    )


def assess(p, series):
    stop = series[:, 0].searchsorted(p.t)
    a = series[max(0, stop - 304) : stop]
    require(
        len(a) == 304
        and a[0, 0] == p.t - 19 * FOUR
        and a[-1, 0] == p.t - 900
        and np.all(np.diff(a[:, 0]) == 900)
    )
    x = aggregate(a.reshape(19, 16, 6))
    d = p.side
    h = d * x[:, 2 if d == 1 else 3]
    low = d * x[:-1, 3 if d == 1 else 2]
    start = 17 - int(np.argmin(low[::-1]))
    peaks = [int(i) for i in highs(h) if i > start and h[i] > max(h[start:i])]
    require(len(peaks) == p.pushes and d * x[-1, 4] > max(h[:-1]))
    if len(peaks) < 2:
        return Channel("early")
    if min(x[:, 5]) <= 0:
        return Channel("inactive")
    i, j = peaks[-2:]
    return channel(i, j, d * h[i], d * h[j], d * h[-1], x[-1, 4], d)


def tag(plans, data):
    records = {(p.s, p.t): assess(p, data[p.s][0]) for p in plans}
    require(len(records) == len(plans))
    return records
