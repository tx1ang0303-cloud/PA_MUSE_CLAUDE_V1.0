"""Independent checks for path timing, charge-aware break-even, account and isolation results."""

import json
import math
from collections import Counter
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from chain_study import load
from compare import loadcsv
from entry_audit import sample
from harvest import MODES
from verify_minute import require, same


def strength(p, b):
    j = np.flatnonzero(b[:, 0] == p.extreme_end)[0]
    for i in (j - 1, j):
        high, low, cl, op, prev_hi, prev_lo = map(
            lambda n: D(str(n)),
            (b[i, 2], b[i, 3], b[i, 4], b[i, 1], b[i - 1, 2], b[i - 1, 3]),
        )
        if p.side == 1:
            if not (cl > max(op, prev_hi) and cl - low >= high - cl):
                return 0
        elif not (cl < min(op, prev_lo) and high - cl >= cl - low):
            return 0
    return 1


def funding_profile(t, o, sale, rates, d):
    # Only observations through the current stamp enter carry or the reserve.
    carry = np.zeros(len(t))
    reserve = np.zeros(len(t))
    for stamp, r in rates[(rates[:, 0] >= t[0] - 28800) & (rates[:, 0] <= t[-1])]:
        if stamp > t[0]:
            i = int((stamp - t[0]) // 60)
            require(t[i] == stamp)
            carry[i] = d * o[i] * r * (0.5 if sale and stamp > sale else 1.0)
        if stamp % 3600 == 0 and d * r > 0:
            last = t + 60
            mask = (last >= stamp) & (last < stamp + 28800) & (last % 3600 >= 2700)
            reserve[mask] = np.maximum(reserve[mask], d * r)
    return carry.cumsum(), reserve


def initial(p, ref, arrays, f):
    t, o, h, l, c, v = arrays
    paid, res = funding_profile(t, o, 0, f, p.side)
    sold = ref["first"] or ref["trim"] or t[-1]
    eligible = (t < sold) & (v > 0)
    x = ref["entry"]
    gain = p.side * (c - x)
    # Half now, half exactly at entry, after all three fees.
    margin = (
        0.5 * (gain - 0.0019 * (c + x))
        - 0.0019 * x
        - p.entry * 0.0005
        - np.maximum(0, paid)
        - res * p.entry
    )
    profit = eligible & (margin >= 0)
    loss = (
        eligible
        & (p.side * (c - p.entry) < 0)
        & (gain + ref["unit"] * 0.5 <= paid + 0.0014 * (x + c))
    )
    require(not (loss & profit).any())
    return profit, loss


def expected_exit(p, ref, mode, arrays, f, index, tick):
    t, o, h, l, c, v = arrays
    d = p.side
    a = ref["entry"]
    original = (ref["exit_end"], ref["reason"], ref["final_px"])
    if mode == "patient":
        return original
    paid, hold = funding_profile(t, o, t[index], f, d)
    contribution = 0.5 * (d * (o[index] - a) - 0.0019 * (o[index] + a))
    needed = max(0.0, contribution) if mode == "collect" else 0.0
    # Invert the two-leg cash equation with explicit rounding, then track its
    # directional maximum. For cuts the first barrier requires a full recovery.
    debt = (
        needed - contribution + np.maximum(paid, 0.0) + 0.5 * p.entry * (hold + 0.0005)
    )
    value = (d * a + 0.0019 * a + 2 * debt) / (1 - d * 0.0019)
    levels = np.ceil(value / tick - 1e-10) * tick
    usable = (v > 0) & (np.arange(len(v)) >= index)
    if mode == "cut":
        eligible = np.flatnonzero(usable & (levels < d * c - 1e-11))
        if not len(eligible):
            return original
        usable[: eligible[0]] = False
    stops = np.maximum.accumulate(np.where(usable, levels, -np.inf))
    indices = np.flatnonzero(v > 0)
    for i, j in zip(indices[:-1], indices[1:], strict=True):
        if not np.isfinite(stops[i]):
            continue
        last = j == len(t) - 1
        if last and ref["reason"] in (
            "time",
            "gap_stop",
            "crossed_guard",
            "gap_target",
        ):
            return original
        if stops[i] >= d * c[i] - 1e-11:
            return (t[j] + 60, "crossed_guard", o[j])
        if stops[i] >= d * o[j] - 1e-11:
            return (t[j] + 60, "gap_stop", o[j])
        if stops[i] >= min(d * h[j], d * l[j]) - 1e-11:
            level = stops[i]
            if last and ref["reason"] == "stop":
                level = max(level, d * ref["final_px"])
            return (t[j] + 60, "stop", d * level)
    return original


def verify_event(p, ref, mode, e, arrays, f, tick, signals):
    t, o, h, l, c, v = arrays
    profit, loss = signals
    yes = (
        profit
        if mode in ("patient", "collect")
        else loss
        if mode == "cut"
        else (profit | loss)
    )
    if not yes.any():
        require(e == ref)
        return
    i = int(np.argmax(yes))
    j = int(np.flatnonzero((t > t[i]) & (v > 0))[0])
    if j == len(t) - 1 and ref["reason"] in (
        "time",
        "gap_stop",
        "crossed_guard",
        "gap_target",
    ):
        require(e == ref)
        return
    require(
        e["early"] == ("profit" if profit[i] else "loss") and e["decision"] == t[i] + 60
    )
    require(
        e["first"] == (int(t[j]) if profit[i] else 0)
        and e["trim"] == (0 if profit[i] else int(t[j]))
    )
    same(o[j], e["half"] if profit[i] else e["trim_px"])
    action = "patient" if mode == "patient" else "collect" if profit[i] else "cut"
    stamp, why, px = expected_exit(p, ref, action, arrays, f, j, tick)
    if e["exit_end"] != stamp or e["reason"] != why or abs(px - e["final_px"]) > 1e-8:
        raise ValueError(
            (p.key, mode, (stamp, why, px), (e["exit_end"], e["reason"], e["final_px"]))
        )


def signals(src, bank, alts):
    periods, _, ref, pools = load(src, bank)
    with np.load(src / "frames.npz") as z:
        frames = dict(z)
    scores = {r["key"]: int(r["strong"]) for r in loadcsv(alts / "drive.csv")}
    data = json.loads((alts / "events.json").read_text())
    require(
        set(data) == set(MODES) and scores.keys() == {p.key for p in pools["focus"][0]}
    )
    checks = Counter()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for p in pools["focus"][0]:
            k, s = p.key, p.symbol
            good = strength(p, frames[periods[k] + "_" + s])
            require(scores[k] == good)
            checks["decisions"] += 1
            checks["strong_" + p.market] += good
            e = ref["staged"].get(k)
            if e is None:
                require(all(k not in m for m in data.values()))
                continue
            a, f = tape.prices(periods[k], s)
            i, j = a[:, 0].searchsorted([e["entry_time"], e["exit_end"]])
            arrays = a[i:j].T
            sig = initial(p, e, arrays, f)
            require(data["staged"][k] == e == data["drive"][k])
            require(data["adapt"][k] == (e if good else data["dual"][k]))
            for mode in ("collect", "patient", "cut", "dual"):
                verify_event(
                    p,
                    e,
                    mode,
                    data[mode][k],
                    arrays,
                    f,
                    float(tape.meta[s]["tickSz"]),
                    sig,
                )
                checks["path_checks"] += 1
    return checks


def matched(src, bank, alts, d, parts):
    actual = json.loads((d / "summary.json").read_text())
    attr = json.loads((parts / "summary.json").read_text())
    entries = json.loads((alts / "events.json").read_text())
    periods, _, _, _ = load(src, bank)
    counters = Counter()
    diagnostics = {}
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for bp in (7, 14, 19):
            baseline = {r["key"]: r for r in loadcsv(d / f"staged_{bp}_0_trades.csv")}
            for m in MODES:
                tag = f"{m}_{bp}_0"
                rows = loadcsv(parts / (tag + ".csv"))
                require([x["key"] for x in rows] == list(baseline))
                larger = 0
                for x in rows:
                    k = x["key"]
                    e = entries[m][k]
                    b = baseline[k]
                    s = e["symbol"]
                    q = float(b["qty"]) * float(tape.meta[s]["ctVal"])
                    fee = bp / 10000
                    a, f = tape.prices(periods[k], s)
                    i, j = a[:, 0].searchsorted([e["entry_time"], e["exit_end"]])
                    price = a[i:j]
                    sale = e["first"] or e["trim"] or int(price[-1, 0])
                    half = (
                        e["half"]
                        if e["first"]
                        else e["trim_px"]
                        if e["trim"]
                        else e["final_px"]
                    )
                    side = e["side"]
                    payment = 0.0
                    upper1 = upper2 = float(x["net"])
                    rates = f[(f[:, 0] > e["entry_time"]) & (f[:, 0] < e["exit_end"])]
                    payments = {stamp: r * side for stamp, r in rates}

                    def cash(px):
                        return (
                            0.5
                            * q
                            * ((side - fee) * px - (side + fee) * e["entry"] - payment)
                        )

                    for t, o, h, l, c, v in price:
                        payment += payments.get(t, 0) * o
                        if t == sale:
                            same(cash(half), x["first"])
                        if t > e["entry_time"] and t <= sale and v > 0:
                            upper1 = max(upper1, cash(o) + float(x["runner"]))
                            upper2 = max(
                                upper2, max(cash(l), cash(h)) + float(x["runner"])
                            )
                    same(upper1, x["best_open"])
                    same(upper2, x["best_extreme"])
                    same(cash(e["final_px"]), x["runner"])
                    same(float(x["first"]) + float(x["runner"]), x["net"])
                    same(b["net"], x["prior"])
                    larger += int(float(x["net"]) < min(0.0, float(b["net"])) - 1e-8)
                    counters["matches"] += 1
                z = attr[tag]
                same(math.fsum(float(x["net"]) for x in rows), z["net"])
                same(
                    z["net"] + z["new"] + z["resized"] + z["skipped"],
                    actual[tag]["net"],
                )
                diagnostics[tag] = dict(
                    larger_individual_loss=larger,
                    early_reductions=sum(r["action"] != "reference" for r in rows),
                    early_profit_sold_negative=sum(
                        r["action"] == "profit" and float(r["first"]) < 0 for r in rows
                    ),
                )
    return dict(counts=counters, cases=diagnostics)


def inspect(src, bank, prior, alternatives, study, attribution, depth=None):
    result = sample(study, None, prior, depth, exit_only=True)
    result["paths"] = signals(src, bank, alternatives)
    result["isolation"] = matched(src, bank, alternatives, study, attribution)
    first = {v["key"]: v["strong"] for v in loadcsv(alternatives / "drive.csv")}
    require(first == {v["key"]: v["strong"] for v in loadcsv(study / "evidence.csv")})
    print(study, result["checks"], result["paths"], result["isolation"]["counts"])
    return result


def audit(previous, recent, late, lp, depth, early, past, pp, out):
    a = inspect(
        previous / "inputs",
        previous / "bank",
        previous / "old",
        recent,
        late,
        lp,
        depth,
    )
    b = inspect(
        previous / "earlier",
        previous / "early_bank",
        previous / "fresh",
        early,
        past,
        pp,
    )
    accepted = {k: all(z["gates"][k]["passed"] for z in (a, b)) for k in MODES}
    print(accepted)
    with out.open("x") as f:
        json.dump(
            dict(recent=a, earlier=b, accepted=accepted), f, indent=1, allow_nan=False
        )


if __name__ == "__main__":
    import sys

    audit(*map(Path, sys.argv[1:]))
