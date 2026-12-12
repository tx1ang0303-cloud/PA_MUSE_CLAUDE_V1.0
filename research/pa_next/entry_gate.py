"""Rolling ex ante permission for a paper order. No broker transport."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite, sqrt
from statistics import fmean, stdev

from channel import DAY, WEEK, monday


@dataclass(frozen=True)
class Observation:
    key: str
    market: str
    family: str
    side: int
    signal: int
    settled: int
    net: float
    pressure: float
    reserved: bool = False
    valid: bool = True

    def cell(self):
        return (self.market, self.family, self.side)


@dataclass(frozen=True)
class Evidence:
    asof: int
    market: str
    family: str
    side: int
    cutoff: int
    last_signal: int
    last_close: int
    fills: int
    weeks: int
    base_weekly: float | None
    stress_weekly: float | None
    stress_floor: float | None
    base_total: float
    stress_total: float
    invalid: int
    state: str

    def accepts(self, stamp, market, family, side, policy="robust"):
        if (
            not self.asof <= stamp < self.asof + WEEK
            or (self.market, self.family, self.side) != (market, family, side)
            or self.last_close >= self.asof
            or self.last_signal >= self.cutoff
            or self.cutoff != self.asof - 4 * DAY
            or self.fills < 30
            or self.weeks < 8
            or self.invalid
        ):
            return False
        if policy == "mean":
            return (
                self.base_weekly is not None
                and self.base_weekly > 0
                and self.base_total > 0
            )
        return (
            policy == "robust"
            and self.state == "eligible"
            and self.stress_floor is not None
            and self.stress_floor > 0
            and self.base_total > 0
            and self.stress_total > 0
        )


class Archive:
    """Built from the fixed historical universe. Check the embargo before inspecting a return."""

    def __init__(self, records):
        self.groups = defaultdict(list)
        seen = set()
        for r in records:
            if r.reserved is not False:
                continue
            if r.key in seen:
                raise ValueError("duplicate trade")
            if (
                type(r.signal) is not int
                or type(r.settled) is not int
                or r.signal <= 0
                or r.settled <= r.signal
                or r.side not in (-1, 1)
                or r.market not in ("crypto", "stock")
                or r.family not in ("follow", "failure")
            ):
                raise ValueError("malformed trade")
            seen.add(r.key)
            self.groups[r.cell()].append(r)
        for group in self.groups.values():
            group.sort(key=lambda r: r.signal)
        self.cache = {}

    def score(self, stamp, market, family, side):
        asof = monday(stamp)
        group = market, family, side
        key = (asof, *group)
        if key in self.cache:
            return self.cache[key]
        cutoff = asof - 4 * DAY
        span = asof - 26 * WEEK
        weeks = defaultdict(list)
        n = bad = last_signal = last_close = 0
        base = pressure = 0.0
        for r in self.groups.get(group, ()):
            if r.signal < span:
                continue
            if r.signal >= cutoff:
                break
            if (
                r.settled >= asof
                or r.valid is not True
                or not all(isfinite(x) for x in (r.net, r.pressure))
                or r.pressure > r.net
            ):
                bad += 1
                continue
            last_signal = max(last_signal, r.signal)
            last_close = max(last_close, r.settled)
            n += 1
            base += r.net
            pressure += r.pressure
            weeks[monday(r.signal)].append((r.net, r.pressure))
        weekly = [fmean(x[0] for x in v) for v in weeks.values()]
        stressed = [fmean(x[1] for x in v) for v in weeks.values()]
        avg = fmean(weekly) if weekly else None
        stress = fmean(stressed) if stressed else None
        floor = (
            stress - stdev(stressed) / sqrt(len(stressed))
            if len(stressed) > 1
            else None
        )
        if bad:
            state = "unverified"
        elif n < 30 or len(weeks) < 8:
            state = "sparse"
        elif avg <= 0 or base <= 0:
            state = "base_failed"
        elif stress <= 0 or pressure <= 0:
            state = "stress_failed"
        elif floor <= 0:
            state = "uncertain"
        else:
            state = "eligible"
        evidence = Evidence(
            asof,
            *group,
            cutoff,
            last_signal,
            last_close,
            n,
            len(weeks),
            avg,
            stress,
            floor,
            base,
            pressure,
            bad,
            state,
        )
        self.cache[key] = evidence
        return evidence
