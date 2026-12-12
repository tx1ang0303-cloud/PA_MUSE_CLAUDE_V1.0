"""One illustrative small account per counterfactual. Outcomes are read only after allocation."""

from collections import Counter
from dataclasses import replace
from decimal import ROUND_FLOOR, Decimal
from itertools import groupby

from allocation import (
    Confirmation,
    PaperQueue,
    Request,
    Snapshot,
    money,
    occupancy,
    propose,
    quality,
    valid_book,
)
from bounded_queue import BoundedQueue
from minute import unit
from safety import exposure, group, positive


def day(t):
    return (t + 28800) // 86400


def amounts(p, spec, capital, old=None, *, notional=None):
    # Both pieces must be executable in equal lots. Before any simulated fill.
    m, lot, least = map(lambda key: Decimal(spec[key]), ("ctVal", "lotSz", "minSz"))
    if min(m, lot, least) <= 0 or capital <= 0:
        raise ValueError("invalid sizing basis")
    margin = m * money(p.entry) * Decimal("1.001")
    risk = m * money(unit(p))
    loss_cap = money(capital) * Decimal("0.0025")
    margin_cap = money(capital) * Decimal("0.18")
    if notional is not None:
        if not positive(notional):
            return None
        margin_cap = min(margin_cap, money(notional))
    if old is not None:
        loss_cap = min(loss_cap, money(old.risk))
        margin_cap = min(margin_cap, money(old.margin))
    increments = (
        min(loss_cap / risk, margin_cap / margin) / (2 * lot)
    ).to_integral_value(rounding=ROUND_FLOOR)
    if increments * lot < least:
        return None
    qty = 2 * increments * lot
    return float(qty), float(risk * qty), float(margin * qty)


def choose(
    now,
    block,
    held,
    capital,
    specs,
    policy,
    caps=None,
    *,
    input_order=False,
    side_limits=None,
):
    rules = None
    if side_limits is not None:
        if policy == "replace":
            raise ValueError("direction limits require bounded replacement")
        keys = {(now, *exposure(p.market, p.symbol, p.side)) for p in block}
        if not keys <= side_limits.keys() or any(
            type(side_limits[k]) is not int or not 0 <= side_limits[k] <= 5
            for k in keys
        ):
            raise ValueError("missing direction limit")
        rules = tuple((*k, side_limits[k]) for k in sorted(keys))
    if policy not in ("batch", "fifo", "replace", "bounded"):
        raise ValueError("unknown policy")
    kind = BoundedQueue if policy == "bounded" else PaperQueue
    queue = kind(
        Snapshot(
            "offline",
            1,
            now,
            capital * 0.0125,
            capital * 0.90,
            tuple(held),
            True,
            False,
            True,
            5,
            directions=rules,
        )
    )
    counts = Counter()
    if queue.frozen:
        return [], {}, [], Counter(locked=len(block))
    sizes = {}
    swaps = []
    order = (
        (lambda p: (-quality(p), p.symbol))
        if policy == "batch"
        else (lambda p: p.symbol)
    )
    if input_order and policy not in ("fifo", "bounded"):
        raise ValueError("arrival replay only supports fifo and bounded")
    for p in block if input_order else sorted(block, key=order):
        if side_limits is not None:
            bucket = exposure(p.market, p.symbol, p.side)
            limit = side_limits.get((now, *bucket))
            if type(limit) is not int or not 0 <= limit <= 5:
                raise ValueError("missing direction limit")
            if limit == 0:
                counts["context_veto"] += 1
                continue
            if policy != "bounded" and occupancy(queue.snapshot.slots, bucket) >= limit:
                counts["direction_full"] += 1
                continue
        cap = None
        if caps is not None:
            cap = caps.get(p.key)
            if not positive(cap):
                counts["stale_or_thin"] += 1
                continue
        a = amounts(p, specs[p.symbol], capital, notional=cap)
        if a is None:
            counts["below_minimum"] += 1
            continue
        x = Request(p, a[1], a[2], True, now, True)
        if policy == "bounded":
            trial = propose(queue.snapshot, x)
            if trial.action == "await_cancel":
                victim = next(r for r in queue.snapshot.slots if r.key == trial.victim)
                a = amounts(p, specs[p.symbol], capital, victim, notional=cap)
                if a is None:
                    counts["no_split_after_cap"] += 1
                    continue
                x = replace(x, risk=a[1], margin=a[2])
        sizes[p.key] = a
        decision = queue.submit(x, swap=policy in ("replace", "bounded"))
        if decision.action == "await_cancel":
            # Counterfactual same-clock arrival and ideal zero-fill acknowledgement.
            victim = queue.waiting[0]
            s = queue.snapshot
            reduced = replace(
                s, seq=s.seq + 1, slots=tuple(r for r in s.slots if r.key != victim.key)
            )
            ack = Confirmation(
                s.account, victim.key, victim.exchange_id, "cancelled", 0, True
            )
            decision = queue.confirm(ack, reduced, x)
            if decision.action != "paper_reserve" or quality(p) <= quality(
                victim.request.plan
            ):
                raise AssertionError("unsafe replacement")
            swaps.append(
                dict(
                    signal=now,
                    old=victim.key,
                    new=p.key,
                    weak=quality(victim.request.plan),
                    strong=quality(p),
                    old_risk=victim.risk,
                    new_risk=x.risk,
                    old_margin=victim.margin,
                    new_margin=x.margin,
                )
            )
        if decision.action == "paper_reserve":
            s = queue.snapshot
            work = replace(s.slots[-1], state="working", exchange_id="paper/" + p.key)
            queue.snapshot = replace(s, slots=s.slots[:-1] + (work,))
        else:
            counts[decision.action] += 1
    slots = queue.snapshot.slots
    if len({group(x.symbol) for x in slots}) != len(slots) or not valid_book(
        queue.snapshot
    ):
        raise AssertionError("account limits")
    return [x for x in slots if x.state == "working"], sizes, swaps, counts


def run(
    plans,
    specs,
    payoff,
    policy="batch",
    *,
    caps=None,
    input_order=False,
    side_limits=None,
):
    active = {}
    high = 0
    capital = day_open = 500.0
    current = None
    frozen = False
    decisions = []
    trades = []
    swaps = []
    counts = Counter()

    def settle(t, pnl):
        nonlocal current, capital, day_open, frozen
        if current != day(t):
            current = day(t)
            day_open = capital
            frozen = False
        capital += pnl
        if capital <= day_open * 0.9925:
            frozen = True

    seen = set()
    last = 0
    for now, items in groupby(plans, key=lambda p: p.end):
        block = list(items)
        if now <= last or len({p.symbol for p in block}) != len(block):
            raise ValueError("signal conflict")
        last = now
        for p in block:
            if not quality(p) or p.key in seen:
                raise ValueError("invalid signal")
            seen.add(p.key)
        for key, (t, _, pnl) in sorted(
            list(active.items()), key=lambda pair: pair[1][0]
        ):
            if t <= now:
                settle(t, pnl)
                del active[key]
        settle(now, 0.0)
        if frozen or capital <= 0:
            counts["daily_freeze"] += len(block)
            continue
        selected, sizes, changes, reject = choose(
            now,
            block,
            [r[1] for r in active.values()],
            capital,
            specs,
            policy,
            caps,
            input_order=input_order,
            side_limits=side_limits,
        )
        counts.update(reject)
        swaps.extend(changes)
        high = max(high, len(active) + len(selected))
        if high > 5:
            raise AssertionError("oversubscribed")
        for x in selected:
            p = x.request.plan
            qty, risk, margin = sizes[x.key]
            info = dict(
                key=p.key,
                signal=now,
                symbol=p.symbol,
                score=quality(p),
                capital=capital,
                qty=qty,
                risk=risk,
                margin=margin,
            )
            e = payoff(p)
            decisions.append(dict(info, filled=int(e is not None)))
            if e is None:
                continue
            amount = float(e["net_r"]) * risk
            row = dict(info, **{"net": amount, "stress": e["stress_r"] * risk})
            row.update(e)
            trades.append(row)
            active[x.key] = (
                e["exit_end"],
                replace(x, state="position", filled=1),
                amount,
            )
    return (
        trades,
        decisions,
        swaps,
        dict(
            counts,
            peak_slots=high,
            plans=len(seen),
            reserved=len(decisions),
            fills=len(trades),
            swaps=len(swaps),
        ),
    )
