"""Causal trend pressure at an existing higher-timeframe PA decision."""

from dataclasses import dataclass

import numpy as np

from allocation import SplitPlan, money, quality
from verify_minute import require

POLICIES = ("focus", "gap", "thrust", "early", "impulse", "prefer")
ARRIVALS = ("focus", "impulse", "upgrade")


@dataclass(frozen=True)
class Evidence:
    plan: SplitPlan
    gap: bool
    thrust: bool
    turns: tuple
    prior_level: float
    pullback: float

    def allow(self, policy):
        if policy not in POLICIES:
            raise ValueError("unknown trend policy")
        if policy in ("focus", "prefer"):
            return True
        if policy == "gap":
            return self.gap
        if policy == "thrust":
            return self.thrust
        if policy == "early":
            return len(self.turns) < 2
        return (self.gap or self.thrust) and len(self.turns) < 2

    def export(self):
        p = self.plan
        return dict(
            key=p.key,
            stamp=p.end,
            symbol=p.symbol,
            side=p.side,
            setup=p.setup,
            market=p.market,
            anchor=p.extreme_end,
            prior_level=self.prior_level,
            pullback=self.pullback,
            turns="|".join(map(str, self.turns)),
            push=len(self.turns) + 1,
            score=quality(p),
            **{name: int(self.allow(name)) for name in POLICIES},
        )


def assess(p, b):
    if (
        type(p) is not SplitPlan
        or not p.gate
        or not quality(p)
        or p.known_at != p.end
        or b.ndim != 2
        or b.shape[1] != 8
        or len(b) < 21
    ):
        raise ValueError("invalid plan or history")
    j = b[:, 0].searchsorted(p.extreme_end)
    require(
        19 <= j < len(b) - 1
        and len(b) - 1 - j <= 8
        and b[j, 0] == p.extreme_end
        and b[j - 19, 0] == p.wave_start
        and b[-1, 0] == p.end
    )
    a = b[j - 19 :]
    t, o, h, l, c, v, idx, _ = a.T
    require(
        np.isfinite(a).all()
        and np.all(np.diff(t) > 0)
        and np.all(np.diff(idx) == 1)
        and np.all(
            (v > 0) & (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c))
        )
    )
    if p.side == -1:
        o, h, l, c = -o, -l, -h, -c
    level = h[:19].max()
    require(c[19] > level and max(h[20:]) < h[19])
    trough = l[20:].min()
    gap = bool(trough > level)
    thrust = all(
        c[i] > o[i] and c[i] > c[i - 1] and 2 * money(c[i]) >= money(h[i]) + money(l[i])
        for i in (18, 19)
    )
    record = h[0]
    armed = False
    turns = []
    for i in range(1, 19):
        if h[i] > record:
            record = h[i]
            armed = True
        elif armed and h[i] < h[i - 1] and l[i] < l[i - 1]:
            turns.append(int(t[i]))
            armed = False
    return Evidence(
        p, gap, thrust, tuple(turns), float(p.side * level), float(p.side * trough)
    )


def evidence(src, seq, periods):
    with np.load(src / "frames.npz") as f:
        panels = dict(f)
    grades = {}
    for p in seq:
        b = panels[periods[p.key] + "_" + p.symbol]
        require(p.key not in grades)
        grades[p.key] = assess(p, b[: b[:, 0].searchsorted(p.end, side="right")])
    return grades


def bound(p, grades):
    row = grades.get(p.key)
    if not isinstance(row, Evidence) or row.plan != p:
        raise ValueError("missing or mismatched evidence")
    return row


def priority(plans, grades):
    if not plans:
        raise ValueError("empty batch")

    def rank(p):
        row = bound(p, grades)
        if p.end != plans[0].end:
            raise ValueError("missing or mismatched evidence")
        return (not row.allow("impulse"), -quality(p), p.symbol)

    return sorted(plans, key=rank)
