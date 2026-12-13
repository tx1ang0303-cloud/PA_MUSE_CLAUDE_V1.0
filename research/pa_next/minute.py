"""Minute path for paper system positions. Base and stressed payoffs share fills."""

from collections import deque
from math import isfinite

from allocation import SplitPlan, quality
from exits import grid, ratchet
from lock_guard import RULES as PRE_SALE
from lock_guard import PreSale
from stage_exit import EARLY, Stages, debit_rate
from swing_guard import Pullback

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


def lock_level(d, entry, gross, cost, carry, remaining, peak, tick):
    """Solve net proceeds at exit for half the best closed net mark."""
    if d not in (-1, 1) or remaining not in (1.0, 0.5) or peak <= 0 or tick <= 0:
        raise ValueError("profit floor inputs")
    needed = (0.5 * peak - gross + cost + carry) / remaining
    return grid((entry + d * needed) / (1 - d * FEE), tick, d)


def funding_stop(p, entry, remaining, gross, cost, paid, tick):
    """Residual stressed loss budget, preserving five bp for exit slippage."""
    if remaining not in (0.5, 1.0) or not isfinite(paid) or paid <= 0:
        raise ValueError("funding guard inputs")
    d = p.side
    floor = -unit(p) + remaining * p.entry * 0.0005
    needed = (floor - gross + 2 * cost + paid) / remaining
    return grid((entry + d * needed) / (1 - 2 * d * FEE), tick, d)


def walk(
    p,
    half,
    tick,
    data,
    rates,
    mode,
    *,
    owner,
    order="stop",
    hours=24,
    secure=False,
    funding_guard=False,
    premise=None,
    trace=None,
    stage_rule="trim",
    retest=False,
    overlay="none",
    not_before=None,
    net_guard=None,
    entry_test=None,
    wait_minutes=None,
    take_bounce=False,
    trial=None,
):
    extension = None
    trial_guard = None
    step_guard = None
    half_guard = None
    mirror = None
    if trial is not None:
        from bar_protection import Protection

        if (
            owner != "system"
            or not take_bounce
            or wait_minutes != 15
            or net_guard is not None
            or not isinstance(p, SplitPlan)
            or p.expiry != p.end + 900
        ):
            raise ValueError("protection is restricted to bounded system trials")
        if isinstance(trial, str) and trial.startswith("mid_"):
            from mid_guard import BeforeSale

            trial_guard = BeforeSale(trial, p, tick)
        elif isinstance(trial, str) and trial.startswith("runner_"):
            from runner_guard import Runner

            if half != p.partial or stage_rule != "reserve" or overlay != "staged":
                raise ValueError("runner requires a staged system order")
            extension = step_guard = trial_guard = Runner(trial, p, tick)
        elif trial in ("proof66_protect", "proof66_turn", "quote68_tick"):
            from proof66_entry import Combined

            if half != p.partial or stage_rule != "reserve" or overlay != "staged":
                raise ValueError("combination requires a staged order")
            if trial == "quote68_tick":
                from quote68_lock import Tight

                step_guard = trial_guard = Tight(p, tick)
            else:
                step_guard = trial_guard = Combined(p, tick, trial)
        elif isinstance(trial, str) and trial.startswith("cohort_"):
            from cohort_guard import AfterTarget

            if half != p.partial or stage_rule != "reserve" or overlay != "staged":
                raise ValueError("post-target trial requires staged orders")
            step_guard = trial_guard = AfterTarget(trial, p, tick)
        elif isinstance(trial, str) and trial.startswith("equity_"):
            from equity_guard import EquityGuard

            if half != p.partial or stage_rule != "reserve" or overlay != "staged":
                raise ValueError("equity guard requires a staged order")
            step_guard = trial_guard = EquityGuard(trial, p, tick)
        elif isinstance(trial, str) and trial.startswith("cushion_"):
            from cushion_guard import Cushion

            if half != p.partial or stage_rule != "reserve" or overlay != "staged":
                raise ValueError("cost floor needs a staged order")
            step_guard = trial_guard = Cushion(trial, p, tick)
        elif isinstance(trial, str) and trial.startswith("fade_"):
            from fade_guard import FadeGuard

            if half != p.partial or stage_rule != "reserve" or overlay != "staged":
                raise ValueError("fee protection needs a staged order")
            step_guard = trial_guard = FadeGuard(trial, p, tick)
        elif isinstance(trial, str) and trial.startswith("step_"):
            from step_guard import StepGuard

            if half != p.partial or stage_rule != "reserve" or overlay != "staged":
                raise ValueError("step protection needs a staged order")
            step_guard = trial_guard = StepGuard(trial, p, tick)
        elif isinstance(trial, str) and trial.startswith("pair_"):
            from pair_guard import PairGuard
            from slice_guard import Reference

            if not isinstance(trace, Reference) or trace.key != p.key:
                raise ValueError("missing paired stop tape")
            mirror, trace = trace, None
            half_guard = trial_guard = PairGuard(trial, p, tick, unit(p))
        elif isinstance(trial, str) and trial.startswith("slice_"):
            from slice_guard import SYNC, Reference, Slice

            if trial in SYNC:
                if not isinstance(trace, Reference) or trace.key != p.key:
                    raise ValueError("missing paired stop tape")
                mirror, trace = trace, None

            half_guard = trial_guard = Slice(trial, p, tick, unit(p))
        else:
            trial_guard = Protection(trial, p.end, p.side, p.entry, tick)
    if type(take_bounce) is not bool or take_bounce and wait_minutes != 15:
        raise ValueError("bounce requires a 15-minute wait trial")
    wave = None
    wave_mode = net_guard if net_guard in ("swing_stop", "adaptive") else None
    if wave_mode:
        if not take_bounce or owner != "system":
            raise ValueError("wave overlay requires a bounded system pause")
        net_guard = "bar" if wave_mode == "adaptive" else None
    # Offline PA47/66 delayed orders retain the original expiration.
    proof = entry_test in ("proof66_post", "proof66_recapture")
    if proof and (
        trial not in ("cushion_cost", "proof66_protect", "proof66_turn", "quote68_tick")
        or not p.gate
        or type(not_before) is not int
        or not_before <= p.end
    ):
        raise ValueError("invalid confirmation experiment")
    resting = entry_test == "resting"
    if resting and (
        wait_minutes != 15
        or not take_bounce
        or not isinstance(p, SplitPlan)
        or not p.gate
        or p.expiry != p.end + 900
        or trial not in (None, "runner", "mid_immediate")
    ):
        raise ValueError("invalid staged resting order")
    pause = None
    if wait_minutes is not None:
        from rebound import Rebound

        if (
            owner != "system"
            or stage_rule != "reserve"
            or overlay != "staged"
            or premise is None
            or (not (resting or proof) and not_before != p.end)
            or (net_guard is not None and not (net_guard == "bar" and take_bounce))
            or (entry_test is not None and not (resting or proof))
        ):
            raise ValueError("invalid rebound scope")
        pause = Rebound(wait_minutes, p.side, premise, tick, take_bounce=take_bounce)
    if entry_test is not None and (
        (not proof and entry_test not in ("exact", "pullback", "resting"))
        or order != "capped"
        or retest
        or not_before is None
        or (entry_test == "pullback" and not_before <= p.end)
        or overlay != "staged"
    ):
        raise ValueError("invalid staged entry experiment")
    retesting = retest or entry_test in ("pullback", "proof66_post") or resting
    passive = order == "limit" or retesting
    if not_before is not None and (
        type(not_before) is not int
        or not p.end <= not_before < p.expiry
        or not_before % 60
        or order != "capped"
        or retest
        or overlay != "staged"
        or not isinstance(p, SplitPlan)
    ):
        raise ValueError("invalid activation clock")
    if (
        owner != "system"
        or (
            overlay != "none"
            and (stage_rule != "reserve" or not isinstance(p, SplitPlan) or retest)
        )
        or type(retest) is not bool
        or (
            retest
            and (
                stage_rule != "reserve"
                or order != "capped"
                or mode != "swing"
                or premise is None
            )
        )
        or (
            isinstance(p, SplitPlan)
            and (
                half != p.partial
                or mode != "swing"
                or premise is None
                or stage_rule not in ("ladder", "minute_lock", *EARLY)
                or not funding_guard
                or hours != 72
            )
        )
        or type(secure) is not bool
        or (stage_rule in EARLY and (hours != 72 or premise is None))
        or type(funding_guard) is not bool
        or (premise is None and stage_rule != "trim")
        or (secure and mode != "swing")
        or (
            premise is not None
            and (secure or not funding_guard or mode != "swing" or order != "capped")
        )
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
    protection = None
    if net_guard is not None:
        from follow_guard import NetGuard

        if (
            overlay != "staged"
            or stage_rule != "reserve"
            or not isinstance(p, SplitPlan)
        ):
            raise ValueError("net protection requires staged system orders")
        protection = NetGuard(net_guard, d, p.entry, tick)
    tail = deque(maxlen=60)
    planned = unit(p)
    guard = PreSale(overlay, d, p.entry, planned, tick) if overlay in PRE_SALE else None
    stages = (
        Stages(
            d,
            p.entry,
            planned,
            premise,
            tick,
            FEE,
            stage_rule,
            overlay="staged" if guard else overlay,
        )
        if premise is not None
        else None
    )
    first_sale = 0
    final_px = trim_px = 0.0
    stop = p.stop
    first = None
    entry = None
    remaining = 1.0
    gross = cost = carry = peak = 0.0
    best_closed = 0.0
    adjust = False
    updates = 0
    ambiguous = False
    untradeable = 0
    missing = 0
    prev = p.end - 60
    exit_next = False
    reason = ""
    tracker = None
    protected = 0
    structures = 0
    confirmed = False

    def close(size, price):
        nonlocal gross, cost, remaining, final_px
        if size <= 0 or size > remaining:
            raise ValueError("invalid close quantity")
        gross += d * (price - entry) * size
        cost += price * size * FEE
        remaining -= size
        final_px = price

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
        if not_before is not None and t < not_before:
            continue
        if entry is not None:
            settlement = rates.get(t, 0.0) * op * d * remaining
            carry += settlement
            if funding_guard and settlement > 0:
                adjust = True
        proposal = None
        if tracker is not None and first is None:
            proposal = tracker.push(t, op, hi, lo, c, vol)
        if trial_guard:
            trial_guard.bar(t, lo if d == 1 else hi, vol)
        if vol <= 0:
            untradeable += 1
            continue
        fav, adverse = (hi, lo) if d == 1 else (lo, hi)
        opening = False
        if entry is None:
            if retest and not confirmed:
                if d * (fav - p.entry) < 0:
                    continue
                if (
                    d * (adverse - p.stop) <= 0
                    or d * (fav - half) >= 0
                    or d * (c - p.entry) <= 0
                    or d * (c - (hi + lo) / 2) <= 0
                    or t + 60 >= p.expiry
                ):
                    return None
                confirmed = True
                continue
            if retesting and d * (op - half) >= 0:
                return None
            if passive:
                if d * (p.entry - adverse) < tick * (1 - 1e-8):
                    if retesting and d * (fav - half) >= 0:
                        return None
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
                    entry = (
                        p.entry
                        if entry_test == "exact"
                        else grid(p.entry * (1 + d * 0.0005), tick, -d)
                    )
                    if d * (op - entry) > 0:
                        return None
                else:
                    entry = ratchet(d, p.entry, op)
            opening = True
            start = t
            if wave_mode:
                from wave_guard import WaveTrail

                wave = WaveTrail(d, tick, t)
            if stage_rule == "pivot":
                tracker = Pullback(d, tick, t)
            cost = entry * FEE
        if mode == "swing":
            tail.append((t, adverse))
        # Time exits execute on the next observed trade after the deadline.
        if exit_next or d * (op - stop) <= 0 and (not opening or passive):
            close(remaining, op)
            reason = "crossed_guard" if exit_next else "gap_stop"
            break
        if t >= last:
            close(remaining, op)
            reason = "time"
            break
        cut_now = False
        if pause:
            cut_now, new_stop = pause.opening(
                stages, t, op, entry, remaining, first, gross, cost, carry, stop
            )
            if mirror:
                new_stop = mirror.tighten(True, t, d, new_stop)
            elif trace is not None and hasattr(trace, "record_open"):
                trace.record_open(t, new_stop)
            updates += int(new_stop != stop)
            stop = new_stop
        elif stages:
            cut_now = stages.next_open(
                t, op, entry, remaining, first, gross, cost, carry
            )
        if cut_now:
            close(0.5, op)
            trim_px = op
        valid_open = not opening or not passive
        if valid_open and d * (op - p.target) >= 0:
            # If entry and target gapped together, close at the opening print.
            close(remaining, op if opening else p.target)
            reason = "gap_target"
            break
        if valid_open and mode != "fixed" and first is None and d * (op - half) >= 0:
            if remaining == 1:
                close(0.5, op if opening else half)
                first_sale = t
            first = t
        if half_guard and first is None and remaining == 1:
            px = half_guard.reduce(t, op, adverse, stop)
            if px is not None:
                if pause.waiting:
                    pause.finish(t, "partial_stop")
                stages.pending = False
                stages.reduced = t
                close(0.5, px)
                trim_px = px
                ambiguous = ambiguous or d * (fav - half) >= 0
        if d * (adverse - stop) <= 0:
            level = half if mode != "fixed" and first is None else p.target
            ambiguous = (
                ambiguous
                or (opening and not passive and d * (op - p.entry) < 0)
                or d * (fav - level) >= 0
            )
            close(remaining, stop)
            reason = "stop"
            break
        if mode != "fixed" and first is None and d * (fav - half) >= 0:
            if remaining == 1:
                close(0.5, half)
                first_sale = t
            first = t
        if d * (fav - p.target) >= 0:
            close(remaining, p.target)
            reason = "target"
            break
        mark = gross + d * (c - entry) * remaining - cost - c * remaining * FEE - carry
        peak = max(peak, mark)
        # Observe the settlement at the close of this minute. Never backfill a
        # more favorable exit if the new stop is already through the quote.
        if adjust and carry > 0:
            adjusted = ratchet(
                d, stop, funding_stop(p, entry, remaining, gross, cost, carry, tick)
            )
            if d * (adjusted - c) >= 0:
                exit_next = True
            elif adjusted != stop:
                stop = adjusted
                updates += 1
        adjust = False
        if stages is not None:
            extreme = None
            if first is not None and (t + 60) % 900 == 0 and t - start >= 3540:
                extreme = d * min(d * px for stamp, px in tail if stamp > t - 3600)
            new = stages.observe(
                t + 60,
                c,
                mark - cost - c * remaining * FEE,
                remaining,
                first,
                stop,
                entry,
                gross,
                cost,
                carry,
                extreme,
                peak,
                seasoned=t - start >= (1800 if p.market == "stock" else 14400),
                held_seconds=t + 60 - start,
                reserve=remaining * p.entry * debit_rate(rates, t + 60, d)
                if stage_rule == "reserve"
                else 0.0,
            )
            if pause:
                pause.closed(
                    t + 60, c, mark - cost - c * remaining * FEE, first, stages
                )
            if guard and first is None and remaining == 1:
                new = guard.observe(
                    t + 60,
                    start,
                    (op, hi, lo, c),
                    entry,
                    carry,
                    p.entry * debit_rate(rates, t + 60, d),
                    new,
                )
            if proposal is not None and first is None and remaining == 1:
                guarded = stages.on_pullback(proposal, new, c, entry, carry)
                if guarded != new:
                    structures += 1
                new = guarded
            if (
                first is None
                and new != stop
                and not protected
                and stages.floor is not None
                and stages.floor >= 0
            ):
                protected = t + 60
            if wave and t > start:
                new = wave.push(t, op, hi, lo, c, new)
            if protection:
                new = protection.observe(
                    t + 60,
                    c,
                    entry,
                    gross,
                    cost / FEE,
                    carry,
                    remaining * p.entry * debit_rate(rates, t + 60, d),
                    remaining,
                    new,
                    pause_peak=bool(wave and wave.strong),
                )
            if half_guard:
                half_guard.milestone = first is not None
            if step_guard:
                step_guard.candle(t, op, hi, lo, c)
            if trial_guard:
                new = trial_guard.close(
                    t + 60,
                    c,
                    entry,
                    gross,
                    cost / FEE,
                    carry,
                    remaining * p.entry * debit_rate(rates, t + 60, d),
                    remaining,
                    bool(first_sale),
                    new,
                )
            if extension is not None and extension.ready == t + 60:
                from dataclasses import replace

                p = replace(p, target=extension.third)
            if mirror:
                new = mirror.tighten(False, t + 60, d, new)
            if d * (new - stop) < 0:
                raise AssertionError("widening stage")
            if trace is not None:
                trace.append(
                    (t + 60, remaining, stop, new, stages.floor, stages.reduced, first)
                )
            if new != stop:
                updates += 1
                if d * (new - c) >= 0:
                    exit_next = True
                else:
                    stop = new
        elif (t + 60) % 900 == 0:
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
            if secure:
                best_closed = max(best_closed, mark)
                if best_closed > 0:
                    proposal = lock_level(
                        d, entry, gross, cost, carry, remaining, best_closed, tick
                    )
                    new = ratchet(d, new, proposal)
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
    event = dict(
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
        first=first_sale if stages else first or 0,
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
    if stages:
        if protection:
            event.update(
                net_rule=protection.mode,
                net_armed=protection.armed,
                net_changed=protection.changed,
                net_peak=protection.high,
                net_floor=protection.floor,
            )
        if guard:
            event.update(
                arm_at=guard.armed, activation=guard.activated, guard_at=guard.changed
            )
        if overlay != "none":
            event.update(cut_signal=stages.cut_signal, overlay=overlay)
        if stage_rule in EARLY:
            event.update(
                protected=protected, structures=structures, adverse_at=stages.adverse_at
            )
        event.update(
            trim=stages.reduced,
            trim_px=trim_px,
            final_px=final_px,
            milestone=first or 0,
            stress_peak15=stages.high / planned,
            floor_r=stages.floor / planned if stages.floor is not None else None,
        )
    if trial_guard:
        event.update(trial_guard.result())
    if wave:
        event.update(
            wave_steps=wave.steps, wave_raised=wave.raised, wave_strong=wave.skips
        )
    if pause:
        event.update(pause.result(t + 60))
    return event
