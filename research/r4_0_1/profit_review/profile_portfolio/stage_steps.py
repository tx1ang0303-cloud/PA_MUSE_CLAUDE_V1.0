"""Event-yielding adaptation of staged/staged_replay.replay; lists of exit legs are local to each completed bar."""
import bisect
from profile_inputs import candles, guard, rules, sl_legs, split_tps, stock_flat, STOCK, MS

def stage_steps(q, model, lots=None, activate_at_fill=None):
    sign, entry, stop, targets = q["sign"], q["e"], q["sl"], q["tp"]
    key, bars = candles(q["group"], q["sym"])
    first = q["fill"] - (MS if q["group"] == "range" else 0)
    start = bisect.bisect_left(key, first)
    assert key[start] == first
    original = lots if lots is not None else (1 if model == "guard_one_lot" else 120)
    rem = original
    risk = abs(entry-stop)
    inner = sorted((p for p in q["stages"] if 0 < sign*(p-stop) < risk), reverse=sign == 1)
    active_stops = [stop]
    active_targets = []
    tp_count, ambig = 0, 0
    exits = []
    peak, moved, target_stop = entry, False, None
    delayed = model != "fillbar_ladder" if activate_at_fill is None else not activate_at_fill
    # Poll fills occur at the saved close; the delay sensitivity withholds added legs for one entire next bar.
    def close(qty, px, typ, at):
        nonlocal rem
        qty = min(rem, qty)
        if qty:
            cost = q["cw"] if typ.startswith("TP") else q["cl"]
            nr = (sign*(px-entry) - cost*entry)/risk
            exits.append((typ, qty, px, at, nr))
            rem -= qty
    for i in range(start, len(bars)):
        ts, op, hi, lo, last = bars[i]
        at = ts + MS
        if at > q["horizon"]:
            break
        before = len(exits)
        firstbar = i == start
        if firstbar and not delayed:
            active_stops, active_targets = inner + [stop], list(targets)
        adverse, favorable = (lo, hi) if sign == 1 else (hi, lo)
        # On a newly passive-filled candle the favorable print can precede entry. Count it only if proven after entry.
        if firstbar and q["group"] == "range" and sign*(op-entry)>0:
            favorable = last
        stop_plan = sl_legs(active_stops[-1], active_stops[:-1], rem, 1)
        target_plan = split_tps(rem, active_targets, 1)
        if not firstbar or q["kind"] in ("poll", "pullback"):
            # Visible opening gaps are ordered before intrabar highs/lows.
            for p, qty in list(stop_plan):
                if sign*(op-p)<=0:
                    close(qty, op, "SL", at)
                    active_stops.remove(p)
                    stop_plan.remove((p, qty))
            for p, qty in list(target_plan):
                if rem and sign*(op-p)>=0:
                    tp_count = targets.index(p)+1
                    close(qty, p, "TP"+str(tp_count), at)
                    active_targets.remove(p)
                    target_plan.remove((p, qty))
        stop_hit = any(sign*(adverse-p)<=0 for p, _ in stop_plan)
        target_hit = any(sign*(favorable-p)>=0 for p, _ in target_plan)
        if stop_hit and target_hit:
            ambig += 1
        for p, qty in stop_plan:
            if not rem or sign*(adverse-p)>0:
                continue
            # For a newly triggered market order the open can precede the entry.
            after_open = not (firstbar and q["kind"] == "exchange")
            px = op if after_open and sign*(op-p)<0 else p
            close(qty, px, "SL", at)
            active_stops.remove(p)
        for p, qty in target_plan:
            if not rem or sign*(favorable-p)<0:
                continue
            tp_count = targets.index(p)+1
            close(qty, p, "TP"+str(tp_count), at)
            active_targets.remove(p)
        if not rem:
            yield at, exits[before:], rem, None, tp_count, moved, ambig
            return
        if firstbar and delayed:
            active_targets = list(targets)
            active_stops = [p for p in inner if sign*(last-p)>0] + [stop]
        if model.startswith("guard"):
            peak = max(peak,last) if sign == 1 else min(peak,last)
            gain = sign*(peak-entry)/risk
            be = rules.round_to_tick(entry*(1+sign*guard.PROFIT_BE_FEE), q["tick"], up=sign==1)
            candidates = []
            if tp_count >= 2 and len(targets) >= 3:
                candidates.append(targets[0])
            if tp_count >= 1 or gain >= guard.PROFIT_BE_R:
                candidates.append(be)
            if gain >= guard.PROFIT_LOCK_R:
                half = entry + guard.PROFIT_LOCK_FRAC*(peak-entry)
                half = max(be,half) if sign == 1 else min(be,half)
                half = rules.round_to_tick(half, q["tick"], up=sign<0)
                if target_stop is None or sign*(half-target_stop) >= guard.PROFIT_STEP_R*risk-1e-12:
                    candidates.append(half)
            valid = [p for p in candidates if (p<last*.9995 if sign==1 else p>last*1.0005)]
            if valid:
                trial = max(valid) if sign == 1 else min(valid)
                if target_stop is None or sign*(trial-target_stop)>0:
                    target_stop, moved, active_stops = trial, True, [trial]
        if not tp_count and not moved and at-q["fill"] > guard.TIME_STOP_HOURS*3600000:
            close(rem, last, "8h", at)
            yield at, exits[before:], rem, None, tp_count, moved, ambig
            return
        if q["sym"] in STOCK and stock_flat(q["group"], q["system"], at):
            close(rem, last, "session", at)
            yield at, exits[before:], rem, None, tp_count, moved, ambig
            return
        yield at, exits[before:], rem, active_stops[-1], tp_count, moved, ambig
