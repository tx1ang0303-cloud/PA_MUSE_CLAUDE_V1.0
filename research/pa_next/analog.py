"""Matched, completed historical decisions. This module receives no account or order API."""

from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isfinite

import numpy as np

from allocation import SplitPlan, quality, split_rooms
from verify_minute import require

NAMES = ("past", "middle", "late")
K = 32
LAG = 74 * 3600
MODES = ("plain", "early")
RULES = (
    "trend",
    "retest",
    "union",
    "trail",
    "rank",
    "net",
    "stress",
    "resilient",
    "guard",
    "adaptive",
)
QUEUE = ("union", "lift", "adaptive", "sizedLift", "sizedAdaptive")


def reduced_limit(grades, p, old):
    a = old.request.plan
    before, after = grades.get(a), grades.get(p)
    if not (
        type(before) is Grade
        and type(after) is Grade
        and before.valid(a)
        and after.valid(p)
    ):
        return 0.0
    caps = [old.risk]
    for x, y in ((before.debit, after.debit), (before.bad, after.bad)):
        if y < 0:
            caps.append(old.risk * x / y)
    return min(caps)


@dataclass(frozen=True, slots=True)
class Pattern:
    plan: SplitPlan
    source: str
    family: str
    vector: tuple

    def distance(self, r):
        return fsum(
            (a - b) ** 2 for a, b in zip(self.vector, r.vector, strict=True)
        ) + 0.25 * (self.family != r.family)


def feature(p, source, family, bars, *, owner):
    require(type(p) is SplitPlan and p.gate and quality(p) > 0 and owner == "system")
    require(
        source in ("trend", "retest")
        and family
        in (("first", "second") if source == "trend" else ("flag", "lower", "mixed"))
    )
    require(bars.shape == (15, 6) and np.isfinite(bars).all())
    t, o, h, l, c, v = bars.T
    require(
        np.array_equal(t, np.arange(p.end - 900, p.end, 60))
        and np.all((v >= 0) & (h >= o) & (h >= c) & (l <= o) & (l <= c) & (l > 0))
    )
    span = float(max(h) - min(l))
    if min(v) == 0 or span == 0:
        return None
    gap = abs(p.entry - float(c[-1]))
    move = p.side * float(c[-1] - o[0])
    risk = abs(p.entry - p.stop)
    rooms = split_rooms(p)
    return Pattern(
        p,
        source,
        family,
        (
            gap / (gap + span),
            move / span,
            risk / (risk + 0.0028 * p.entry),
            *(min(float(x), 2) / 2 for x in rooms),
        ),
    )


@dataclass(frozen=True, slots=True)
class Result:
    observed: int
    fill: int
    net: float
    stress: float


def outcome(p, e):
    if not e:
        return Result(p.expiry, 0, 0.0, 0.0)
    require(
        e["key"] == p.key
        and p.end <= e["entry_time"] < p.expiry
        and e["entry_time"] < e["exit_end"] < p.end + LAG
    )
    return Result(
        e["exit_end"], 1, e["net_r"] - e["cost_r"], e["net_r"] - 12 * e["cost_r"] / 7
    )


@dataclass(frozen=True, slots=True)
class Grade:
    plan: SplitPlan
    mode: str
    members: tuple
    latest: int
    filled: int
    net: float
    stress: float
    debit: float
    bad: float
    robust: float

    def valid(self, p):
        return (
            self.plan == p
            and self.mode in MODES
            and len(set(self.members)) == len(self.members) == K
            and type(self.latest) is int
            and 0 < self.latest <= p.end - LAG
            and type(self.filled) is int
            and 0 <= self.filled <= K
            and all(
                isfinite(x)
                for x in (self.net, self.stress, self.debit, self.bad, self.robust)
            )
            and self.bad <= self.debit <= 0
            and self.stress <= self.net
            and self.robust <= self.stress + 1e-12
        )


def grade(p, mode, sample, results):
    if len(sample) != K:
        return None
    keys = tuple(v.plan.key for v in sample)
    history = [results[mode][k] for k in keys]
    times = {v.plan.end for v in sample}
    require(
        len(times) == K
        and max(times) <= p.end - LAG
        and all(x.observed < p.end for x in history)
    )
    net = [v.net for v in history]
    stress = [v.stress for v in history]
    low = lambda values: fsum(min(x, 0.0) for x in values) / K
    g = Grade(
        p,
        mode,
        keys,
        max(times),
        sum(r.fill for r in history),
        fsum(net) / K,
        fsum(stress) / K,
        low(net),
        low(stress),
        fsum(sorted(stress)[:-1]) / (K - 1),
    )
    require(g.valid(p))
    return g


def nearest(v, population):
    ranked = {}
    for old in population:
        if old.plan.end > v.plan.end - LAG:
            continue
        require((old.source, old.plan.market) == (v.source, v.plan.market))
        score = v.distance(old), old.plan.key
        if old.plan.end not in ranked or score < ranked[old.plan.end][0]:
            ranked[old.plan.end] = score, old
    return [r for _, r in sorted(ranked.values(), key=lambda x: x[0])[:K]]


def predict(observations, results):
    buckets = defaultdict(list)
    forecasts = {m: {} for m in MODES}
    for v in sorted(observations, key=lambda r: (r.plan.end, r.plan.key)):
        catalog = buckets[v.plan.market, v.source]
        sample = nearest(v, catalog)
        if len(sample) == K:
            for m in MODES:
                forecasts[m][v.plan.key] = grade(v.plan, m, sample, results)
        catalog.append(v)
    return forecasts


def acceptable(plan, source, rule, forecasts):
    require(rule in RULES)
    if rule in ("trend", "retest") and source != rule:
        return None
    if rule in ("trend", "retest", "union", "trail"):
        return "early" if rule == "trail" else "plain"
    k = plan.key
    x, y = (forecasts[m].get(k) for m in MODES)
    if rule == "rank":
        return "plain"
    if not x or not y:
        return None
    require(x.valid(plan) and y.valid(plan) and x.members == y.members)
    if rule == "guard":
        return "early" if y.robust > 0 else None
    if rule == "adaptive" and y.robust > max(0, x.robust) and y.bad >= x.bad:
        return "early"
    return (
        "plain"
        if getattr(x, {"net": "net", "stress": "stress"}.get(rule, "robust")) > 0
        else None
    )


def upgrade(grades, request, old):
    a = old.request.plan
    b = request.plan
    o, n = grades.get(a), grades.get(b)
    if not (
        type(o) is Grade
        and type(n) is Grade
        and o.valid(a)
        and n.valid(b)
        and a.market == b.market
        and a.end == b.end
    ):
        return False
    if n.filled <= o.filled or n.robust <= 0 or not 0 < request.risk <= old.risk:
        return False
    return all(
        getattr(n, g) * request.risk > getattr(o, g) * old.risk + 1e-8
        and getattr(n, l) * request.risk >= getattr(o, l) * old.risk
        for g, l in (("net", "debit"), ("stress", "bad"))
    )
