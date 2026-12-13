"""Frozen, strictly pre-signal measurements for PA continuation orders. Offline."""

from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from allocation import SplitPlan, money, quality
from verify_minute import require

# Stored value is (PA33 path, extra decision at signal close).
ACCOUNT = {
    "focus": ("focus", None),
    "confirm": ("confirm", None),
    "trailC": ("trailC", None),
    "trailF": ("trailF", None),
    "near": ("focus", "near"),
    "body": ("focus", "body"),
    "press": ("focus", "press"),
    "target": ("focus", "target"),
    "pressC": ("confirm", "press"),
    "pressT": ("trailC", "press"),
    "pressF": ("trailF", "press"),
    "nearT": ("trailC", "near"),
}
# Second value here restricts replacements, never ordinary first admissions.
QUEUE = {
    "focus": ("focus", None),
    "confirm": ("confirm", None),
    "trailC": ("trailC", None),
    "qNear": ("focus", "near"),
    "qPress": ("focus", "press"),
    "qConfirm": ("confirm", "press"),
    "qTrail": ("trailC", "press"),
    "onlyPress": ("focus", None),
}
FINAL = {
    "endAll": ("focus", None),
    "endNear": ("focus", "near"),
    "endTrail": ("trailC", "near"),
}


def shortlist(order, chosen):
    # Keep every incumbent in arrival order. Sort only unplaced plans.
    retained = [x.request.plan for x in chosen]
    keys = {p.key for p in retained}
    require([p for p in order if p.key in keys] == retained)
    return retained + sorted(
        (p for p in order if p.key not in keys), key=lambda p: (-quality(p), p.symbol)
    )


def unchanged(chosen, sizes, before, original, requests):
    require(len(requests) <= 1)
    expected = {x.key for x in before}
    retained = expected.copy()
    if requests:
        r = requests[0]
        require(r["old"] in expected and r["new"] not in expected)
        if r["outcome"] in ("missed", "confirmed"):
            expected.remove(r["old"])
            retained.remove(r["old"])
        if r["outcome"] == "confirmed":
            expected.add(r["new"])
    require(expected == {x.key for x in chosen} and len(chosen) == len(expected))
    require(all(original[k] == sizes[k] for k in retained))


@dataclass(frozen=True, slots=True)
class Evidence:
    plan: SplitPlan
    gap: Decimal
    span: Decimal
    move: Decimal
    remaining: Decimal
    favorable: bool
    liquid: bool

    def allow(self, gate):
        if gate is None:
            return True
        if not self.liquid:
            return False
        if gate == "near":
            return self.gap <= self.span
        if gate == "body":
            return self.gap <= self.move
        if gate == "press":
            return self.favorable and self.gap <= self.move
        if gate == "target":
            return self.favorable and self.remaining <= self.move
        raise ValueError("unknown reach gate")

    def export(self):
        p = self.plan
        return dict(
            key=p.key,
            symbol=p.symbol,
            market=p.market,
            end=p.end,
            side=p.side,
            score=quality(p),
            liquid=int(self.liquid),
            gap=str(self.gap),
            span=str(self.span),
            move=str(self.move),
            remaining=str(self.remaining),
            favorable=int(self.favorable),
            **{m: (p.entry if self.allow(g) else "") for m, (_, g) in ACCOUNT.items()},
        )


def measure(p, bars, *, owner):
    """Accept exactly the completed 15 minutes. Missing input aborts the batch."""
    if (
        owner != "system"
        or type(p) is not SplitPlan
        or not p.gate
        or not quality(p)
        or p.expiry != p.end + 900
        or type(p.side) is not int
        or abs(p.side) != 1
    ):
        raise ValueError("invalid paper order")
    require(
        isinstance(bars, np.ndarray)
        and bars.shape == (15, 6)
        and np.isfinite(bars).all()
    )
    t, o, h, l, c, v = bars.T
    require(np.array_equal(t, np.arange(p.end - 900, p.end, 60)))
    require(
        np.all((v >= 0) & (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c)))
    )
    first, high, low, close = map(money, (o[0], max(h), min(l), c[-1]))
    d = p.side
    gap = d * (money(p.entry) - close)
    rest = d * (money(p.partial) - close)
    require(rest > gap > 0)
    return Evidence(
        p,
        gap,
        high - low,
        d * (close - first),
        rest,
        d * (2 * close - high - low) >= 0,
        bool((v > 0).all()),
    )


def grades_for(tape, seq, periods):
    grade = {}
    for p in seq:
        bars, _ = tape.prices(periods[p.key], p.symbol)
        start, end = bars[:, 0].searchsorted([p.end - 900, p.end])
        require(p.key not in grade)
        grade[p.key] = measure(p, bars[start:end], owner="system")
    return grade


def bound(plan, grades):
    e = grades.get(plan.key)
    if type(e) is not Evidence or e.plan != plan:
        raise ValueError("unbound projection")
    return e


def permissions(block, grades, gate):
    if gate not in ("near", "press"):
        raise ValueError("unknown queue gate")
    result = {}
    for p in block:
        e = bound(p, grades)
        # Absent evidence cannot be used to downgrade a victim.
        if e.liquid:
            result[p] = e.allow(gate)
    return result
