"""Account replay with cash and risk reserved until a real terminal event."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import groupby

from account import amounts, choose, day
from allocation import quality
from edge_budget import ceilings
from edge_budget import shock_rate as shock_rate
from paper_size import PaperSize, profile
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


def run(
    seq,
    meta,
    caps,
    guards,
    pending,
    ledger,
    *,
    shock=False,
    budget=None,
    journal=None,
    observe=None,
    execution=None,
    cooldown=None,
    arrivals_test=None,
    preferred=None,
    rank_key=None,
    paired_depth=False,
    split_exit=None,
):
    if split_exit is not None and (
        not callable(split_exit) or journal is None or budget is None
        or execution is not None or arrivals_test is not None
    ):
        raise ValueError("split exit requires the offline cash and risk ledger")
    sizing = profile(budget)
    if sizing is not PaperSize.CURRENT and (
        not shock
        or journal is None
        or arrivals_test is not None
        or rank_key is not None
        or preferred is not None
    ):
        raise ValueError("Size study requires a reconciled batch and shock budget")
    if (
        type(paired_depth) is not bool
        or paired_depth
        and (execution is None or arrivals_test is None)
    ):
        raise ValueError(
            "paired depth needs both arrival clocks and an execution replay"
        )
    if rank_key is not None and (preferred is not None or arrivals_test is not None):
        raise ValueError("choose only one admission order")
    if preferred is not None and arrivals_test is not None:
        raise ValueError("batch ranks cannot reorder asynchronous arrivals")
    if type(shock) is not bool or (budget is not None and not shock):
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
    if journal is not None and budget is None:
        raise ValueError("journal requires cash budget")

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
        if journal is not None:
            for stamp, change in journal.drain(now):
                settle(stamp, change)
                budget.settled(stamp, capital)
        ready = sorted(
            [(k, z) for k, z in active.items() if z.until <= now],
            key=lambda a: a[1].until,
        )
        for stamp, batch in groupby(ready, key=lambda a: a[1].until):
            finished = []
            for k, z in batch:
                if z.fill:
                    finished.append(z.realized)
                if journal is None:
                    settle(stamp, z.realized)
                del active[k]
            if cooldown is not None and finished:
                cooldown.completed(stamp, finished)
            if budget is not None and journal is None:
                budget.settled(stamp, capital)
        settle(now, 0.0)
        if cooldown is not None and cooldown.block(now, block):
            costs["loss_pause"] += len(block)
            continue
        if frozen or capital <= 0:
            costs["daily_freeze"] += len(block)
            continue
        held = [z.slot(now) for z in active.values()]
        limits = ceilings(block, held, caps, capital, sizing=sizing) if shock else caps
        if budget is not None:
            constrained = budget.restrict(now, block, held, dict(limits), capital)
            require(all(0 <= constrained[p.key] <= limits[p.key] for p in block))
            limits = constrained
        if observe is not None:
            observe(now, tuple(block), tuple(held), capital, dict(limits))
        if arrivals_test is None:
            if rank_key is not None:
                block = sorted(block, key=rank_key)
            ranked = preferred is not None or rank_key is not None
            if preferred is not None:
                from impulse import priority

                block = priority(block, preferred)
            selected, sizes, swaps, reject = choose(
                now,
                block,
                held,
                capital,
                meta,
                "fifo" if ranked else "batch",
                limits,
                side_limits=guards,
                input_order=ranked,
                sizing=sizing,
            )
            require(not swaps)
        else:
            require(
                shock
                and budget is not None
                and journal is not None
                and (execution is None or paired_depth)
            )
            selected, sizes, reject = arrivals_test(
                now, block, held, capital, meta, limits, guards, pending
            )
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
            if e and execution is not None and p.market == "stock":
                # Only full-size or rejected. Check after slot reservation.
                require(m0 <= z.cap + 1e-8 and z.renewals == 0)
                e = execution(p, e, q0)
                if e is None:
                    reason = "book_reject"
            decisions.append(dict(request, filled=int(e is not None)))
            costs[reason] += 1
            pnl = fill = 0
            until = z.release
            risk, margin = r0, m0
            q = q0
            if e:
                lot = amounts(
                    p,
                    meta[p.symbol],
                    capital,
                    notional=min(z.cap, limits[k]),
                    sizing=sizing,
                )
                require(lot is not None)
                q, risk, margin = lot
                if arrivals_test is not None:
                    # A later trigger cannot restore lots removed by a replacement cap.
                    require(z.hit >= x.request.checked_at)
                    if q > q0:
                        q, risk, margin = q0, r0, m0
                if execution is not None and p.market == "stock":
                    require(q == q0)
                require(
                    q <= q0 and risk <= r0 and margin <= m0 and margin <= z.cap + 1e-8
                )
                costs["smaller"] += int(q < q0)
                if split_exit is not None:
                    piece = split_exit(p, e, q)
                    require(piece["key"] == k and piece["entry_time"] == e["entry_time"]
                            and piece["entry"] == e["entry"] and piece["exit_end"] >= e["exit_end"]
                            and not {"qty", "margin", "risk", "net"}.intersection(piece))
                    e = piece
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
                if journal is not None:
                    journal.register(trade)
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
    if journal is not None:
        for stamp, change in journal.drain(
            max((z.until for z in active.values()), default=last)
        ):
            settle(stamp, change)
            budget.settled(stamp, capital)
        journal.verify(capital)
    elif budget is not None:
        final = sorted(active.values(), key=lambda z: z.until)
        for stamp, batch in groupby(final, key=lambda z: z.until):
            for z in batch:
                settle(stamp, z.realized)
            budget.settled(stamp, capital)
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
