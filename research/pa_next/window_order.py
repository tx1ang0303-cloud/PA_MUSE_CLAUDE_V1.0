"""Single parent decision, one possible execution. No account or order endpoints."""

from dataclasses import dataclass, replace

import numpy as np

from allocation import money, quality
from floor_probe import readplan
from legs_inputs import rates
from liquid_study import limit
from regime_study import replay
from verify_minute import require

CLOCKS = ("prior", "cancel", "bar", "guard", "checked")


def duration(p):
    if p.market == "crypto":
        return 14400
    if p.market == "stock" and p.exit_by and p.exit_by >= p.end + 1800:
        return 1800
    raise ValueError("signal outside session")


@dataclass(frozen=True)
class Touch:
    time: int
    adverse: int


def inspect(p, a):
    i, j = a[:, 0].searchsorted([p.end, p.end + duration(p)])
    z = a[i:j]
    require(np.array_equal(z[:, 0], np.arange(p.end, p.end + duration(p), 60)))
    high, low = z[:, 2], z[:, 3]
    active = z[:, 5] > 0

    def first(mask):
        idx = np.flatnonzero(active & mask)
        return int(z[idx[0], 0]) if len(idx) else 0

    return Touch(
        first(high >= p.entry if p.side == 1 else low <= p.entry),
        first(low <= p.stop if p.side == 1 else high >= p.stop),
    )


def child(p, touch):
    """Adapt only the entry slice to PA23. Deadline and evidence remain parent-anchored."""
    if not p.end <= touch < p.end + duration(p) or touch % 60:
        raise ValueError("invalid touch")
    at = touch // 900 * 900
    end = p.exit_by if p.market == "stock" else p.end + 72 * 3600
    if at == p.end:
        return p
    q = replace(
        p,
        key=f"pa1/{p.market}/{p.symbol}/{at}/{p.setup}/{p.side}",
        end=at,
        expiry=at + 900,
        decision_time=at,
        exit_by=end,
    )
    require(quality(q) == quality(p) > 0)
    return q


def outcomes(row, specs, a, f, trace=None):
    p = readplan(row)
    seen = inspect(p, a)
    events = {}
    if seen.time:
        q = child(p, seen.time)
        for mode in ["reserve"] + (["green"] if int(row["abc"]) else []):
            log = [] if trace else None
            e = replay(
                q,
                row,
                specs,
                {p.symbol} if row["cohort"] == "D" else set(),
                a,
                rates(f, q.end),
                rule=mode,
                trace=log,
            )
            if e:
                require(
                    e["entry_time"] == seen.time and not e["missing"] and not e["trim"]
                )
                e.update(signal=p.end, key=p.key)
                if trace:
                    trace(mode, e, p, log)
                events[mode] = e
    require(not events or ("green" in events) == bool(int(row["abc"])))
    return seen, events


@dataclass(frozen=True)
class Pending:
    reason: str
    release: int
    cap: float
    renewals: int
    hit: int
    adverse: int


def terminal(p, mode, seen, a, spec, initial):
    """Pending state at resolution. Do not pass these results to the allocator."""
    if mode not in CLOCKS or not quality(p) or not initial > 0:
        raise ValueError("invalid window")
    checked = mode == "checked"
    t = p.end
    until = p.expiry if mode in ("prior", "cancel") else t + duration(p)
    adverse = seen.adverse if mode not in ("prior", "bar") else 0
    cost = initial
    n = 0

    def finish(why, release):
        # Exclude observations unavailable at the actual resolution time.
        return Pending(
            why,
            release,
            cost,
            n,
            seen.time if 0 < seen.time < release else 0,
            seen.adverse if 0 < seen.adverse < release else 0,
        )

    while t < until:
        if adverse and t >= adverse + 120:
            return finish("invalid", t)
        gap = checked and t > p.end and (t - p.end) % 900 == 0
        if checked and t > p.end + 60 and (t - p.end) % 900 == 60:
            cost = min(cost, limit(a, t))
            # Existing order expired. A zero cap, a prior breach or an unavailable
            # two-lot minimum cannot be made eligible by later turnover.
            if adverse and adverse < t:
                return finish("invalid", t)
            lot = money(spec["lotSz"])
            pairs = (money(spec["minSz"]) / lot).to_integral_value(
                rounding="ROUND_CEILING"
            )
            if money(cost) < 2 * pairs * lot * money(spec["ctVal"]) * money(
                p.entry
            ) * money("1.001"):
                return finish("thin", t)
            n += 1
        if t == seen.time:
            if gap:
                return finish("missed", t + 60)
            return finish("trigger", t + 60)
        t += 60
    return finish("expired", until)
