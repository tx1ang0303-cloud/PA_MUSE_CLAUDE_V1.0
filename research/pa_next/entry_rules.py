"""Closed pullback evidence and realized-loss clock. No inferred intrabar turns."""

import math
from dataclasses import asdict, dataclass

import numpy as np

from allocation import money, quality
from verify_minute import require

POLICIES = ("focus", "defend", "hold", "seasoned", "pause", "combined")
DAY = 86400


@dataclass(frozen=True)
class Evidence:
    key: str
    stamp: int
    market: str
    two: int
    strong: int
    broken: int
    age_seconds: int

    def allow(self, policy):
        if policy in ("focus", "pause"):
            return True
        if policy in ("defend", "combined"):
            return not (self.two or self.strong)
        if policy == "hold":
            return self.broken == 0
        if policy == "seasoned":
            return self.age_seconds >= 30 * DAY
        raise ValueError("unknown entry policy")

    def export(self):
        return {**asdict(self), **{p: int(self.allow(p)) for p in POLICIES}}


def assess(p, b, listed_ms):
    if not quality(p) or b.ndim != 2 or b.shape[1] != 8 or len(b) < 21:
        raise ValueError("invalid decision")
    t = b[:, 0]
    k = int(np.searchsorted(t, p.extreme_end))
    require(
        k >= 19
        and 1 <= len(b) - k - 1 <= 8
        and t[k] == p.extreme_end
        and t[-1] == p.end
    )
    x = b[k - 19 :]
    require(
        np.isfinite(x).all()
        and (np.diff(x[:, 0]) > 0).all()
        and (np.diff(x[:, 6]) == 1).all()
        and (x[:, 5] > 0).all()
    )
    require(
        np.all(
            (x[:, 3] > 0)
            & (x[:, 2] >= np.maximum(x[:, 1], x[:, 4]))
            & (x[:, 3] <= np.minimum(x[:, 1], x[:, 4]))
        )
    )
    if type(listed_ms) is not int or not 0 < listed_ms <= 1000 * int(x[0, 0]):
        raise ValueError("listing clock")
    d = p.side
    hi, lo = (2, 3) if d == 1 else (3, 2)
    level = max(d * x[:19, hi])
    require(d * x[19, 4] > level)
    two = strong = broken = 0
    prior_against = False
    for j in range(20, len(x)):
        stamp = int(x[j, 0])
        o, h, l, c = (d * money(x[j, col]) for col in (1, hi, lo, 4))
        adverse = c < o
        if adverse and prior_against and c < d * money(x[j - 1, 4]) and not two:
            two = stamp
        if (
            adverse
            and c < d * money(x[j - 1, lo])
            and 3 * (c - l) <= h - l
            and not strong
        ):
            strong = stamp
        if c <= money(level) and not broken:
            broken = stamp
        prior_against = adverse
    return Evidence(
        p.key, p.end, p.market, two, strong, broken, (p.end * 1000 - listed_ms) // 1000
    )


class Pause:
    """Only accepts completed net trades. Unfilled reservations do not reset a run."""

    def __init__(self):
        self.until = 0
        self.streak = 0
        self.clock = 0
        self.history = []
        self.skipped = []

    def completed(self, stamp, amounts):
        values = list(amounts)
        if (
            type(stamp) is not int
            or stamp <= self.clock
            or not values
            or not all(math.isfinite(v) for v in values)
        ):
            raise ValueError("unreconciled losses")
        self.clock = stamp
        net = math.fsum(values)
        self.streak = self.streak + 1 if net < 0 else 0
        if self.streak >= 2:
            self.until = stamp + DAY
        self.history.append(
            dict(
                time=stamp,
                net=net,
                count=len(values),
                streak=self.streak,
                until=self.until,
            )
        )

    def block(self, stamp, plans):
        if stamp < self.clock:
            raise ValueError("future settlement")
        if stamp >= self.until:
            return False
        self.skipped.extend(
            dict(time=stamp, key=p.key, until=self.until) for p in plans
        )
        return True
