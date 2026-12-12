"""Minute path for paper system positions. Base and stressed payoffs share fills."""

from collections import deque
from math import isfinite

from allocation import quality
from exits import grid, ratchet

FEE = 0.0007


def unit(p):
    # Precommitted price-risk unit includes 10 bp gap allowance and stressed costs.
    adverse = p.stop - p.side * 0.001 * p.entry
    return p.side * (p.entry - adverse) + 2 * FEE * (p.entry + adverse)


def move(p, stop, entry, mark, tick, carry, remaining, partial, mode):
    if mode == "fixed":
        return stop
    d = p.side
    basis = (entry * (1 + d * FEE) + d * max(0.0, carry / remaining)) / (1 - d * FEE)
    advance = d * (mark - basis) * (1 - d * FEE)
    proposed = stop
    if partial:
        proposed = ratchet(d, stop, basis + d * max(0.0, d * (mark - basis)) / 2)
    elif mode == "guard":
        if advance >= unit(p):
            proposed = ratchet(d, stop, basis)
        elif advance >= unit(p) / 2:
            proposed = ratchet(d, stop, (entry + p.stop) / 2)
    if proposed == stop:
        return stop
    return ratchet(d, stop, grid(proposed, tick, d))


def walk(p, half, tick, data, rates, mode, *, owner, order="stop", hours=24):
    if (
        owner != "system"
        or mode not in {"fixed", "split", "guard", "swing"}
        or order not in {"limit", "stop", "capped"}
        or type(hours) is not int
        or hours not in (24, 72)
        or not quality(p)
        or not isfinite(tick)
        or tick <= 0
        or p.side * (half - p.entry) <= 0
        or p.side * (p.target - half) <= 0
    ):
        raise ValueError("invalid replay request")
    d = p.side
    last = min(p.end + hours * 3600, p.exit_by or p.end + hours * 3600)
    tail = deque(maxlen=60)
    planned = unit(p)
    stop = p.stop
    first = None
    entry = None
    remaining = 1.0
    gross = cost = carry = peak = 0.0
    updates = 0
    ambiguous = False
    untradeable = 0
    missing = 0
    prev = p.end - 60
    exit_next = False
    reason = ""

    def close(size, price):
        nonlocal gross, cost, remaining
        if size <= 0 or size > remaining:
            raise ValueError("invalid close quantity")
        gross += d * (price - entry) * size
        cost += price * size * FEE
        remaining -= size

    for stamp, op, hi, lo, c, vol in data:
        t = int(stamp)
        if t < prev + 60:
            raise ValueError("unexpected minute order")
        if t != prev + 60:
            # Never manufacture a price across a missing record.
            if entry is None:
                raise ValueError("gap during entry window " + p.key)
            missing += (t - prev) // 60 - 1
        if entry is None and t >= p.expiry:
            return None
        prev = t
        if entry is not None:
            carry += rates.get(t, 0.0) * op * d * remaining
        if vol <= 0:
            untradeable += 1
            continue
        fav, adverse = (hi, lo) if d == 1 else (lo, hi)
        opening = False
        if entry is None:
            if order == "limit":
                if d * (p.entry - adverse) < tick * (1 - 1e-8):
                    continue
                # No passive improvement. If the order was not filled at the open,
                # only the close is certain to occur after the penetration.
                entry = p.entry
                if d * (p.entry - op) < tick * (1 - 1e-8):
                    threshold = half if mode != "fixed" else p.target
                    ambiguous = d * (fav - threshold) >= 0 and d * (c - threshold) < 0
                    fav = c
            else:
                if d * (fav - p.entry) < 0:
                    continue
                if order == "capped":
                    # Worst accepted execution, rounded toward the trigger. No later retry.
                    entry = grid(p.entry * (1 + d * 0.0005), tick, -d)
                    if d * (op - entry) > 0:
                        return None
                else:
                    entry = ratchet(d, p.entry, op)
            opening = True
            start = t
            cost = entry * FEE
        if mode == "swing":
            tail.append((t, adverse))
        # Time exits execute on the next observed trade after the deadline.
        if exit_next or d * (op - stop) <= 0 and (not opening or order == "limit"):
            close(remaining, op)
            reason = "crossed_guard" if exit_next else "gap_stop"
            break
        if t >= last:
            close(remaining, op)
            reason = "time"
            break
        valid_open = not opening or order != "limit"
        if valid_open and d * (op - p.target) >= 0:
            # If entry and target gapped together, close at the opening print.
            close(remaining, op if opening else p.target)
            reason = "gap_target"
            break
        if valid_open and mode != "fixed" and first is None and d * (op - half) >= 0:
            close(0.5, op if opening else half)
            first = t
        if d * (adverse - stop) <= 0:
            level = half if mode != "fixed" and first is None else p.target
            ambiguous = (
                ambiguous
                or (opening and order != "limit" and d * (op - p.entry) < 0)
                or d * (fav - level) >= 0
            )
            close(remaining, stop)
            reason = "stop"
            break
        if mode != "fixed" and first is None and d * (fav - half) >= 0:
            close(0.5, half)
            first = t
        if d * (fav - p.target) >= 0:
            close(remaining, p.target)
            reason = "target"
            break
        mark = gross + d * (c - entry) * remaining - cost - c * remaining * FEE - carry
        peak = max(peak, mark)
        if (t + 60) % 900 == 0:
            if mode == "swing":
                new = stop
                if first is not None:
                    basis = (
                        entry * (1 + d * FEE) + d * max(0.0, carry / remaining)
                    ) / (1 - d * FEE)
                    new = ratchet(d, stop, grid(basis, tick, d))
                    if t - start >= 3540:
                        worst = d * min(
                            d * px for stamp, px in tail if stamp > t - 3600
                        )
                        new = ratchet(d, new, grid(worst - d * tick, tick, -d))
            else:
                new = move(
                    p, stop, entry, c, tick, carry, remaining, first is not None, mode
                )
            if d * (new - stop) < 0:
                raise AssertionError("stop widened")
            if new != stop:
                updates += 1
                if d * (new - c) >= 0:
                    exit_next = True
                else:
                    stop = new
    else:
        if entry is None and prev + 60 >= p.expiry:
            return None
        raise ValueError("cannot resolve path " + p.key)
    if remaining != 0 or d * (stop - p.stop) < 0:
        raise AssertionError("unsafe settlement")
    net = gross - cost - carry
    return dict(
        key=p.key,
        symbol=p.symbol,
        market=p.market,
        signal=p.end,
        setup=p.setup,
        side=d,
        entry_time=start,
        entry=float(entry),
        initial_stop=p.stop,
        stop=stop,
        half=half,
        target=p.target,
        first=first or 0,
        exit_end=t + 60,
        reason=reason,
        updates=updates,
        ambiguous=int(ambiguous),
        missing=missing,
        zero=untradeable,
        unit=planned,
        gross_r=gross / planned,
        cost_r=cost / planned,
        carry_r=carry / planned,
        net_r=net / planned,
        stress_r=(net - cost) / planned,
        peak_r=peak / planned,
        giveback_r=(max(0.0, peak - net) / planned if peak > 0 else 0.0),
        red=int(peak > 0 and net < 0),
        overrun=int(net < -planned),
        stress_overrun=int(net - cost < -planned),
    )
