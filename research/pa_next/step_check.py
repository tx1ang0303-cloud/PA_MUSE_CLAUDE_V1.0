"""Reconstruct the signed swing from raw price prefixes and independently check each stop."""

import math
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D

import numpy as np

from slice_review import check_path
from verify_minute import require, same


def round_signed(px, step, up):
    return (px / step).to_integral_value(
        rounding=ROUND_CEILING if up else ROUND_FLOOR
    ) * step


def protection(p, e, a, f, tick, mode):
    d = p.side
    birth = e["entry_time"]
    done = e["exit_end"]
    first, cut = e["first"], e["trim"]
    low, high = (3, 2) if d > 0 else (2, 3)
    i, j = a[:, 0].searchsorted([birth, done])
    segment = a[i:j]
    require(len(segment) and segment[0, 0] == birth and segment[-1, 0] == done - 60)
    tick = D(str(tick))
    # No execution in a bar without a trade. A gap resets the pattern.
    record = []
    trail = []
    stop_at = -math.inf
    bear = None
    top = None
    locked = False
    payments = {
        int(t): float(r)
        for t, r in f[slice(*f[:, 0].searchsorted([p.end - 28800, done]))]
    }
    paid = 0.0
    for k, row in enumerate(segment):
        t = int(row[0])
        if t > birth and t in payments:
            paid += d * row[1] * payments[t]
        if not row[5]:
            require(k + 1 < len(segment))
            trail = []
            top = bear = None
            continue
        if k + 1 == len(segment):
            break
        require(d * row[low] > stop_at)
        sold = bool(first and first <= t)
        if (
            cut
            and t >= cut
            or (mode == "step_post" and not sold)
            or (mode in ("step_pre", "step_cost_pre") and sold)
        ):
            continue
        close = d * row[4]

        def suggest(reason, raw, signed, close=close, t=t):
            nonlocal stop_at
            if signed * d > 0 and D(str(close)) - signed >= tick:
                record.append((t + 60, reason, float(raw), float(signed * d)))
                stop_at = max(stop_at, float(signed))
                return True
            return False

        if sold and not locked and mode != "step_follow":
            tgt = d * D(str(p.partial))
            locked = suggest("target", p.partial, round_signed(tgt, tick, True))
        if t == birth or t == first:
            trail = []
            top = bear = None
            continue
        if trail and t != trail[-1][0] + 60:
            trail = []
            top = bear = None
        if trail:
            prior = trail[-1]
            found = bear is not None and close > max(top, d * row[1])
            if found:
                level = min([d * r[low] for r in trail[bear:]] + [d * row[low]])
                price = round_signed(D(str(level)), tick, False) - tick
                suggest("after" if sold else "before", d * level, price)
                if mode in ("step_cover", "step_cost_pre", "step_follow") and not sold:
                    # Reverse the signed net exit constraint with adverse funding.
                    at = t + 60
                    hour = at - at % 3600
                    prior_rate = (
                        max(
                            [0.0]
                            + [d * payments.get(hour - i * 3600, 0.0) for i in range(8)]
                        )
                        if at - hour >= 2700
                        else 0
                    )
                    basis = D(str(e["entry"]))
                    reserve = D(str(prior_rate * p.entry))
                    owed = (
                        D(str(max(paid, 0))) + reserve + D(str(p.entry)) * D("0.0005")
                    )
                    guard = round_signed(
                        (basis * (D(d) + D("0.0019")) + owed) / (1 - d * D("0.0019")),
                        tick,
                        True,
                    )
                    suggest("cost", d * guard, guard)
                bear = None
            elif (
                bear is None and close < d * prior[4] and d * row[low] < d * prior[low]
            ):
                bear = len(trail)
        trail.append(row)
        top = d * row[high] if top is None else max(top, d * row[high])
    return record


def audit_path(p, e, b, tape, mode):
    check_path(e, b, p, tape, mode)
    a, f = tape.prices("range", p.symbol)
    d = p.side
    require(e["exit_end"] <= b["exit_end"] and e["first"] in (0, b["first"]))
    if mode == "step_post":
        require(e["first"] == b["first"])
        if not b["first"]:
            require(not e["steps"])
            for k in ("exit_end", "net_r", "stop"):
                same(e[k], b[k])
    expected = protection(p, e, a, f, float(tape.meta[p.symbol]["tickSz"]), mode)
    require(len(e["steps"]) == len(expected))
    last = e["initial_stop"]
    changed = []
    for (t, reason, raw, px, old, out), r in zip(e["steps"], expected, strict=True):
        require((t, reason) == r[:2] and d * (old - last) >= -1e-10)
        same(raw, r[2])
        same(px, r[3])
        same(d * out, max(d * px, d * old))
        last = out
        if old != out:
            changed.append((t, out))
    require(d * (e["stop"] - last) >= -1e-10)
    tick = float(tape.meta[p.symbol]["tickSz"])

    def mid(opening, level):
        proposal = (opening + level) * 0.5 + d * e["entry"] * 0.0005
        return float(round_signed(D(str(d * proposal)), D(str(tick)), True)) * d

    if e["trim"] not in (0, b["trim"]):
        # A closer stop can invalidate the minimum clearance for an optional pause.
        require(
            changed
            and e["trim"] == b["wait_start"] == e["cut_signal"]
            and e["wait_reason"] == "immediate"
        )
        op = a[np.searchsorted(a[:, 0], e["trim"]), 1]
        same(op, e["trim_px"])
        live = max(d * changed[-1][1], d * b["wait_old"]) * d
        require(
            changed[-1][0] <= e["trim"] and d * (op - mid(op, live)) < tick * (1 - 1e-8)
        )
    if e["exit_end"] < b["exit_end"]:
        require(changed and e["reason"] in ("stop", "gap_stop"))
        row = a[np.searchsorted(a[:, 0], e["exit_end"] - 60)]
        last_level = changed[-1][1]
        require(d * ((row[3] if d == 1 else row[2]) - e["stop"]) <= 0)
        if e["stop"] != last_level:
            require(e["wait_start"] >= changed[-1][0])
            same(e["wait_old"], last_level)
            same(e["wait_stop"], mid(e["wait_px"], last_level))
            same(e["stop"], e["wait_stop"])
        same(e["final_px"], min(d * row[1], d * e["stop"]) * d)
    return len(changed)


def collateral(trades, mult):
    if mult not in (1, 5, 10, 20, 30, 50, 100):
        raise ValueError("unknown comparison")
    reserves = []
    shortfalls = []
    for r in trades:
        e, s, q, d = (
            float(r["entry"]),
            float(r["initial_stop"]),
            float(r["units"]),
            int(r["side"]),
        )
        require(d in (-1, 1) and q > 0 and d * (e - s) > 0)
        exit_at = s - d * 0.02 * e
        require(exit_at > 0)
        need = q * (abs(e - exit_at) + 0.0019 * (e + exit_at) + 0.01 * e)
        capital = q * e / mult
        reserves.append(capital)
        shortfalls.append(capital - need)
    return {
        "mult": mult,
        "n": len(trades),
        "margin_max": max(reserves, default=0),
        "below": sum(x < 0 for x in shortfalls),
        "thinnest": min(shortfalls, default=0),
    }
