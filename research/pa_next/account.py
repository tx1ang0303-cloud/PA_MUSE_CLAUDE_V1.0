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
    comparable,
    fits,
    money,
    occupancy,
    quality,
    valid_book,
    weaker,
)
from bounded_queue import BoundedQueue
from edge_budget import ceilings, swap_limit
from minute import unit
from paper_size import PaperSize
from safety import exposure, group, positive


def day(t):
    return (t + 28800) // 86400


def amounts(p, spec, capital, old=None, *, notional=None, sizing=PaperSize.CURRENT):
    if type(sizing) is not PaperSize:
        raise ValueError("Expected offline batch sizing")
    # Both pieces must be executable in equal lots. Before any simulated fill.
    m, lot, least = map(lambda key: Decimal(spec[key]), ("ctVal", "lotSz", "minSz"))
    if min(m, lot, least) <= 0 or capital <= 0:
        raise ValueError("invalid sizing basis")
    margin = m * money(p.entry) * Decimal("1.001")
    risk = m * money(unit(p))
    loss_cap = money(capital) * money(sizing.single)
    margin_cap = money(capital) * money(sizing.nominal)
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


def resize(queue, x, spec, capital, cap):
    """Try each weaker incumbent with its own executable pair of lots."""
    s = queue.snapshot
    attempted = False
    for old in weaker(s, x):
        limit = min(cap, swap_limit(x.plan, old)) if queue.shock else cap
        basis = old
        if queue.projected_cap:
            from analog import reduced_limit

            ceiling = reduced_limit(queue.forecasts, x.plan, old)
            if ceiling <= 0:
                continue
            basis = replace(old, risk=ceiling)
        a = amounts(x.plan, spec, capital, basis, notional=limit)
        if a is None:
            attempted = True
            continue
        trial = replace(x, risk=a[1], margin=a[2])
        if queue.recheck and not queue.better(trial, old):
            continue
        if fits(s, trial, [r for r in s.slots if r.key != old.key]):
            return (trial, a), attempted
    return None, attempted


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
    delay=None,
    edges=None,
    dual=False,
    shock=False,
    upgrade=None,
    single_attempt=False,
    forecasts=None,
    projected_cap=False,
    sizing=PaperSize.CURRENT,
):
    if type(sizing) is not PaperSize or (
        sizing is not PaperSize.CURRENT and policy != "batch"
    ):
        raise ValueError("Alternate sizes require offline batch replay")
    if type(projected_cap) is not bool or (projected_cap and forecasts is None):
        raise ValueError("missing projected cost estimates")
    if forecasts is not None and (not shock or not isinstance(forecasts, dict)):
        raise ValueError("historical comparison requires strict replacement checks")
    if type(single_attempt) is not bool or (single_attempt and not shock):
        raise ValueError("single attempt requires the guarded, delayed paper queue")
    if upgrade is not None and not shock:
        raise ValueError("upgrade requires shock and delayed checks")
    if type(shock) is not bool or (
        shock and not (dual and delay is not None and caps is not None)
    ):
        raise ValueError("guarded replacement requires capped, delayed, dual mode")
    if type(dual) is not bool or dual and (policy != "bounded" or edges is not None):
        raise ValueError("dual targets require bounded paper mode without scores")
    if edges is not None and policy != "bounded":
        raise ValueError("value comparison requires bounded queue")
    if delay is not None and (not input_order or policy != "bounded" or caps is None):
        raise ValueError(
            "delayed confirmations need bounded paper arrivals and capacity"
        )
    if any(not comparable(p, block[0]) for p in block):
        raise ValueError("mixed grades")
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
        ),
        **(
            dict(
                dual=True,
                shock=shock,
                upgrade=upgrade,
                forecasts=forecasts,
                projected_cap=projected_cap,
            )
            if dual
            else {}
            if edges is None
            else {"edges": edges}
        ),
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
        if single_attempt and counts["requests"]:
            break
        stamp = queue.snapshot.now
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
            if delay is not None and stamp > now:
                cap = delay.cap(p, stamp, cap)
                if not positive(cap):
                    counts["late_ineligible"] += 1
                    continue
        a = amounts(p, specs[p.symbol], capital, notional=cap, sizing=sizing)
        if a is None:
            counts["below_minimum"] += 1
            continue
        x = Request(p, a[1], a[2], True, stamp, True)
        if policy == "bounded" and queue.preview(x, swap=False).action == "hold":
            candidate, too_small = resize(queue, x, specs[p.symbol], capital, cap)
            if candidate:
                x, a = candidate
            elif too_small:
                counts["no_split_after_cap"] += 1
                continue
        sizes[p.key] = a
        decision = queue.submit(
            x,
            swap=policy in ("replace", "bounded")
            and (delay is None or stamp + 60 < p.expiry),
        )
        if decision.action == "await_cancel":
            victim = queue.waiting[0]
            s = queue.snapshot
            reduced = replace(
                s, seq=s.seq + 1, slots=tuple(r for r in s.slots if r.key != victim.key)
            )
            ack = Confirmation(
                s.account, victim.key, victim.exchange_id, "cancelled", 0, True
            )
            if delay is None:
                decision = queue.confirm(ack, reduced, x)
            else:
                counts["requests"] += 1
                at = stamp + 60
                delay.log.append(
                    dict(
                        start=stamp,
                        ack=at,
                        old=victim.key,
                        new=p.key,
                        old_risk=victim.risk,
                        old_margin=victim.margin,
                        request_risk=x.risk,
                        request_margin=x.margin,
                        risk=0.0,
                        margin=0.0,
                        outcome="uncertain",
                    )
                )
                if delay.crossed(victim.request.plan, at):
                    # A touch cannot certify zero fills. Keep the old exposure and halt this batch.
                    decision = queue.confirm(replace(ack, verified=False), s, None)
                    if decision.action != "reconcile" or not queue.frozen:
                        raise AssertionError("unverified receipt")
                    counts["uncertain"] += 1
                    break
                reduced = delay.advance(reduced, at)
                fresh_cap = delay.cap(p, at, cap)
                sized = amounts(p, specs[p.symbol], capital, x, notional=fresh_cap)
                fresh = (
                    replace(x, checked_at=at, risk=sized[1], margin=sized[2])
                    if sized
                    else None
                )
                decision = queue.confirm(ack, reduced, fresh)
                if decision.action == "abandon":
                    delay.log[-1].update(outcome="missed")
                    counts["missed"] += 1
                    continue
                if fresh is None or not sized:
                    raise AssertionError("invalid settlement")
                x = fresh
                delay.log[-1].update(outcome="confirmed", risk=x.risk, margin=x.margin)
                sizes[p.key] = sized
                counts["confirmed"] += 1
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
    delay=None,
    edges=None,
    dual=False,
    shock=False,
):
    if type(shock) is not bool or (
        shock
        and (
            caps is None
            or policy not in ("fifo", "bounded")
            or not input_order
            or (policy == "bounded" and (delay is None or not dual))
        )
    ):
        raise ValueError("bad stress replay policy")
    if type(dual) is not bool or dual and (policy != "bounded" or edges is not None):
        raise ValueError("invalid dual target configuration")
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
        if shock and (
            (last and now - last < 900) or any(p.expiry != now + 900 for p in block)
        ):
            raise ValueError("overlapping pending replay requires a persistent book")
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
        held = [r[1] for r in active.values()]
        limits = ceilings(block, held, caps, capital) if shock else caps
        selected, sizes, changes, reject = choose(
            now,
            block,
            held,
            capital,
            specs,
            policy,
            limits,
            input_order=input_order,
            side_limits=side_limits,
            delay=delay,
            edges=edges,
            dual=dual,
            shock=shock and policy == "bounded",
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
            if delay is not None:
                info["submitted_at"] = x.request.checked_at
                if e is not None and e["entry_time"] < info["submitted_at"]:
                    raise AssertionError("retroactive fill")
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
