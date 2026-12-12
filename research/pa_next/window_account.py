"""Account replay with cash and risk reserved until a real terminal event."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from math import isfinite

from account import amounts, choose, day
from allocation import quality
from verify_minute import require


@dataclass(frozen=True)
class Exposure:
    original: object
    until: int
    fill: int
    realized: float
    risk: float
    margin: float

    def slot(self, now):
        # Future path data is never visible in the book. A fill in the current
        # minute is still an open reservation until the minute closes.
        if self.fill and self.fill < now:
            req = replace(self.original.request, risk=self.risk, margin=self.margin)
            return replace(
                self.original,
                request=req,
                risk=self.risk,
                margin=self.margin,
                state="position",
                filled=1,
            )
        return replace(self.original, state="reserved", exchange_id="")


def shock_rate(plan, gap):
    """Cost per reserved notional if the exit gaps past the ORIGINAL stop."""
    if type(gap) is not float or gap not in (0.01, 0.02) or not quality(plan):
        raise ValueError("invalid adverse scenario")
    d = plan.side
    entry = plan.entry * (1 + d * 0.0005)
    exit_level = plan.stop - d * gap * plan.entry
    if exit_level <= 0:
        raise ValueError("invalid adverse price")
    return (d * (entry - exit_level) + 0.0019 * (entry + exit_level)) / (
        plan.entry * 1.001
    )


def ceilings(block, held, caps, capital):
    if not isfinite(capital) or capital <= 0 or len(held) > 5 or not block:
        raise ValueError("bad capital or occupancy")
    used = sum(shock_rate(x.request.plan, 0.01) * x.margin for x in held)
    slots = max(1, min(5 - len(held), len(block)))
    budget = max(0.0, min(capital * 0.0025, (capital * 0.0125 - used) / slots))
    return {p.key: min(caps[p.key], budget / shock_rate(p, 0.01)) for p in block}


def run(seq, meta, caps, guards, pending, ledger, *, shock=False):
    if type(shock) is not bool:
        raise ValueError("invalid stress mode")
    active = {}
    high = 0
    capital = day_open = 500.0
    current = None
    frozen = False
    trades = []
    decisions = []
    costs = Counter()
    history = []

    def settle(t, amount):
        nonlocal capital, current, day_open, frozen
        if current != day(t):
            current = day(t)
            day_open = capital
            frozen = False
        capital += amount
        if capital <= day_open * 0.9925:
            frozen = True

    last = 0
    for now, group in groupby(seq, key=lambda p: p.end):
        block = list(group)
        require(now > last and len({p.symbol for p in block}) == len(block))
        last = now
        for k, z in sorted(list(active.items()), key=lambda a: a[1].until):
            if z.until <= now:
                settle(z.until, z.realized)
                del active[k]
        settle(now, 0.0)
        if frozen or capital <= 0:
            costs["daily_freeze"] += len(block)
            continue
        held = [z.slot(now) for z in active.values()]
        limits = ceilings(block, held, caps, capital) if shock else caps
        selected, sizes, swaps, reject = choose(
            now, block, held, capital, meta, "batch", limits, side_limits=guards
        )
        require(not swaps)
        costs.update(reject)
        high = max(high, len(active) + len(selected))
        costs["pending_across_batches"] += sum(x.state == "reserved" for x in held)
        require(high <= 5)
        for x in selected:
            p = x.request.plan
            k = p.key
            q0, r0, m0 = sizes[k]
            request = dict(
                key=k,
                signal=now,
                symbol=p.symbol,
                score=quality(p),
                capital=capital,
                qty=q0,
                risk=r0,
                margin=m0,
            )
            z = pending[k]
            e = ledger.get(k) if z.reason == "trigger" else None
            reason = "collar" if not e and z.reason == "trigger" else z.reason
            decisions.append(dict(request, filled=int(e is not None)))
            costs[reason] += 1
            pnl = fill = 0
            until = z.release
            risk, margin = r0, m0
            q = q0
            if e:
                lot = amounts(
                    p, meta[p.symbol], capital, notional=min(z.cap, limits[k])
                )
                require(lot is not None)
                q, risk, margin = lot
                require(
                    q <= q0 and risk <= r0 and margin <= m0 and margin <= z.cap + 1e-8
                )
                costs["smaller"] += int(q < q0)
                fill = e["entry_time"]
                require(fill == z.hit and fill + 60 == z.release)
                until = e["exit_end"]
                pnl = e["net_r"] * risk
                trade = dict(
                    request,
                    qty=q,
                    risk=risk,
                    margin=margin,
                    net=pnl,
                    stress=e["stress_r"] * risk,
                )
                trade.update(e)
                trades.append(trade)
            require(k not in active and until > now)
            active[k] = Exposure(x, until, fill, pnl, risk, margin)
            history.append(
                dict(
                    key=k,
                    **asdict(z),
                    result=reason,
                    until=until,
                    entry_time=fill,
                    qty=q,
                    risk=risk,
                    margin=margin,
                )
            )
    return (
        trades,
        decisions,
        history,
        dict(
            costs,
            plans=len(seq),
            reserved=len(decisions),
            fills=len(trades),
            peak_slots=high,
        ),
    )
