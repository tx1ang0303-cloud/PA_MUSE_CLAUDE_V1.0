"""Independent price, clock, fee, floor, and receipt checks for the portable archive."""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

from compare import loadcsv
from floor_probe import readplan
from payoff_study import SETS
from payoff_verify import check_e
from regime_study import replay
from retention import METHODS, Tape
from stage_verify import path
from verify_minute import audit, require, same


def pre_sale(e, tick, a, f):
    # Restrict the active series to completed bars before TP1 and before the exit minute.
    i = e["entry_time"]
    end = min(e["exit_end"] - 60, e["first"] or e["exit_end"])
    l, h = np.searchsorted(a[:, 0], [i, end])
    z = a[l:h]
    stamps = z[:, 0]
    require(np.array_equal(stamps, np.arange(i, end, 60)))
    close = z[:, 4]
    settlement = f[(f[:, 0] > i) & (f[:, 0] < end)]
    payments = np.zeros(len(z))
    idx = np.searchsorted(stamps, settlement[:, 0])
    d = e["side"]
    payments[idx] = z[idx, 1] * d * settlement[:, 1]
    carry = payments.cumsum()
    x = e["entry"]
    fee = (x + close) * 0.0007
    ordinary = (close - x) * d - fee - carry
    stress = ordinary - fee
    return z, ordinary, stress, stress + np.minimum(carry, 0)


def confirm_pivots(e, tick, z):
    # Reconstruct full bars in batches. Reset the formation across holes or illiquid blocks.
    start = e["entry_time"]
    begin = (start // 900 + 1) * 900
    arr = z[z[:, 0] >= begin]
    arr = arr[: len(arr) // 15 * 15].reshape(-1, 15, 6)
    d = e["side"]
    levels = {}
    prior = crest = base = None
    for block in arr:
        live = block[:, 5] > 0
        if not live[0] or not live[-1] or sum(live) < 12:
            prior = crest = base = None
            continue
        prices = block[live, 2:4] * d
        swing, low = np.max(prices), np.min(prices)
        closing = block[-1, 4] * d
        if base is not None:
            base = min(low, base)
            if closing > max(crest, block[0, 1] * d):
                units = Fraction(str(float(base * d))) / Fraction(str(tick))
                steps = (math.floor(units) if d == 1 else math.ceil(units)) - d
                levels[int(block[-1, 0]) + 60] = steps * tick
                base = None
                crest = swing
        else:
            if prior is not None and low < prior:
                base = low
            crest = max(swing, crest) if crest is not None else swing
        prior = low
    return levels


def verify_clock(rule, e, p, tick, a, f):
    z, ordinary, stress, conservative = pre_sale(e, tick, a, f)
    t = z[:, 0] + 60
    live = z[:, 5] > 0

    def first(flags):
        index = np.flatnonzero(flags & live)
        return int(t[index[0]]) if len(index) else 0

    principal = ordinary >= e["unit"]
    cover = conservative >= p.entry * 0.0005 + 2 * tick
    if rule == "green":
        principal |= cover
    if rule == "half":
        principal |= cover & (conservative >= 0.5 * e["unit"])
    if rule in ("recover", "reserve"):
        horizon = 14400 if e["market"] == "crypto" else 1800
        start = first(
            (t % 900 == 0)
            & (z[:, 0] >= e["entry_time"] + horizon)
            & (stress <= -0.5 * e["unit"])
        )
        require(start == e["adverse_at"])
        if start:
            principal |= (t > start) & cover
    require(first(principal) == e["protected"])


def check_reserves(trace, p, e, a, f):
    # Independently value a stop on each eligible minute. Rates enter only after settlement.
    start = e["entry_time"]
    d = p.side
    t0, t1 = np.searchsorted(f[:, 0], [start - 28800, e["exit_end"]])
    local = f[t0:t1]
    payments = []
    for t, x in local:
        if t <= start:
            continue
        i = np.searchsorted(a[:, 0], t)
        require(i < len(a) and a[i, 0] == t)
        fraction = 0.5 if e["first"] and t > e["first"] else 1.0
        payments.append((t, a[i, 1] * x * d * fraction))
    n = 0
    hist = {}
    for at, left, old, new, floor, _, first in trace:
        require(d * (new - old) >= 0 and at < e["exit_end"])
        if floor is None or at % 3600 < 2700:
            continue
        hour = at // 3600
        if hour not in hist:
            hist[hour] = max([0.0] + [d * x for t, x in local if at - 28800 <= t < at])
        rate = hist[hour]
        if rate <= 0:
            continue
        n += 1
        out = (1 - left) * e["half"] + left * new
        paid = math.fsum(v for t, v in payments if t < at)
        proceeds = d * (out - e["entry"]) - 0.0014 * (out + e["entry"]) - max(0.0, paid)
        need = floor + left * p.entry * (0.0005 + rate)
        require(proceeds + 1e-10 * p.entry >= need)
    return n


def block_checks(tape, out):
    modes = (
        "principal",
        "recover",
        "reserve",
        "half",
        "green",
        "pivot",
        "minute_lock",
        "ladder",
    )
    banks = {k: json.loads((out / (k + "_paths.json")).read_text()) for k in modes}
    ref = banks["ladder"]
    require(all(set(g) == set(ref) for g in banks.values()))
    checks = 0
    structure = 0
    reserves = 0
    changes = 0
    for row in sorted(tape.rows, key=lambda q: (q["period"], q["symbol"], q["end"])):
        p = readplan(row)
        tick = float(tape.meta[p.symbol]["tickSz"])
        a, f = tape.prices(row["period"], p.symbol)
        if p.key not in ref:
            continue
        baseline = ref[p.key]
        for mode in modes:
            e = banks[mode][p.key]
            require(
                baseline["entry_time"] == e["entry_time"]
                and e["entry"] == baseline["entry"]
                and e["exit_end"] <= baseline["exit_end"]
            )
            require(
                e["side"] * (e["stop"] - e["initial_stop"]) >= 0 and not e["missing"]
            )
            path(dict(e, qty=1.0, net=e["unit"] * e["net_r"]), a, f, 1.0)
            checks += 1
            if mode in ("principal", "recover", "reserve", "half", "green"):
                verify_clock(mode, e, p, tick, a, f)
            if mode in ("pivot", "reserve"):
                trace = []
                test = replay(
                    p,
                    row,
                    tape.meta,
                    {p.symbol} if row["cohort"] == "D" else set(),
                    a,
                    f,
                    rule=mode,
                    trace=trace,
                )
                require(test == e)
                if mode == "reserve":
                    reserves += check_reserves(trace, p, e, a, f)
                    continue
                z = pre_sale(e, tick, a, f)[0]
                levels = confirm_pivots(e, tick, z)
                count = 0
                for stamp, left, old, new, floor, _, first in trace:
                    require(p.side * (new - old) >= 0 and stamp <= e["exit_end"] - 60)
                    if old != new:
                        changes += 1
                        if (
                            stamp in levels
                            and left == 1
                            and first is None
                            and abs(levels[stamp] - new) < 0.001 * tick
                        ):
                            count += 1
                if count != e["structures"]:
                    raise ValueError(
                        (
                            p.key,
                            count,
                            e["structures"],
                            levels,
                            [
                                (t, old, new)
                                for t, _, old, new, _, _, first in trace
                                if old != new and first is None
                            ],
                        )
                    )
                structure += e["structures"]
    return dict(
        path_marks=checks,
        pivot_stops=structure,
        all_pivot_changes=changes,
        reserve_minutes=reserves,
    ), banks


def check_arrivals(out, label, info, plans, tape, eligible):
    @lru_cache(maxsize=1024)
    def first(key):
        p = plans[key]
        a = tape.prices(p["period"], p["symbol"])[0]
        i, j = np.searchsorted(a[:, 0], [int(p["end"]), int(p["expiry"])])
        d = int(p["side"])
        for t, o, h, l, c, v in a[i:j]:
            if v > 0 and d * ((h if d == 1 else l) - float(p["entry"])) >= 0:
                return int(t)
        return int(p["expiry"])

    samples = loadcsv(out / (label + "_arrivals.csv"))
    receipts = loadcsv(out / (label + "_receipts.csv"))
    log = Counter()
    require(len(samples) == 64 and len(receipts) == info["arrivals"]["requests"])
    for row in receipts:
        a, b = row["old"], row["new"]
        l, h = int(row["start"]), int(row["ack"])
        require(a in eligible and b in eligible and plans[a]["end"] == plans[b]["end"])
        require(
            l >= int(plans[a]["end"])
            and h == l + 60
            and h < int(plans[b]["expiry"])
            and l <= min(first(a), first(b))
        )
        state = row["outcome"]
        require((state == "uncertain") == (first(a) < h))
        if state == "confirmed":
            require(first(b) >= h)
        for k in ["margin", "risk"]:
            require(
                0
                <= float(row[k])
                <= float(row["request_" + k])
                <= float(row["old_" + k])
            )
        log[row["seed"], state] += 1
    for i, s in enumerate(samples):
        require(int(s["seed"]) == i)
        for k in ["uncertain", "confirmed", "missed"]:
            require(int(s[k]) == log[s["seed"], k])
        same(s["delayed_delta_net"], float(s["delayed_net"]) - float(s["fifo_net"]))
    same(
        info["arrivals"]["delay_net"],
        median(float(s["delayed_delta_net"]) for s in samples),
    )
    return len(receipts)


def verify(src, extra, training, prior, out):
    z = json.loads((out / "results.json").read_text())
    require(
        set(z)
        == {
            name + "_" + mode for name in (*SETS, "combined", "F26") for mode in METHODS
        }
    )
    with Tape(src, extra) as tape:
        plans = {r["key"]: r for r in tape.rows}
        report = dict(
            plans=len(plans), independent_f=check_e(training, extra, plans, cohort="F")
        )
        marks, banks = block_checks(tape, out)
        report.update(marks)
        pairs = receipts = ledgers = controls = arrivals = 0
        for label, v in z.items():
            sample, mode = label.split("_", 1)
            eligible = {r["key"] for r in tape.population(sample)}
            require(audit(out, label, v, tape.meta) == v["audit"])
            ledger = loadcsv(out / (label + ".csv"))
            require(set(r["key"] for r in ledger) <= eligible)
            ledgers += 1
            section = v["sections"]["total"]
            require(
                len(ledger) == section["n"]
                and sum(int(r["red"]) for r in ledger) == section["red"]
            )
            control = {r["key"]: r for r in loadcsv(out / (sample + "_ladder.csv"))}
            bank = banks[{"size": "pivot", "capacity": "ladder"}.get(mode, mode)]
            if mode == "ladder" and sample in SETS:
                for suffix in (".csv", "_decisions.csv"):
                    require(
                        (out / (label + suffix)).read_bytes()
                        == (prior / (sample + "_halves" + suffix)).read_bytes()
                    )
                    controls += 1
            matched = loadcsv(out / (label + "_matched.csv"))
            require(len(matched) == len(control) == len(set(r["key"] for r in matched)))
            for r in matched:
                b = control[r["key"]]
                e = bank[r["key"]]
                for k in ["net", "stress"]:
                    same(r["old_" + k], b[k])
                    projected = float(b["risk"]) * e[k + "_r"] * int(r["eligible"])
                    same(r["new_" + k], projected)
                    same(r[k], projected - float(b[k]))
                pairs += 1
            for k in ["net", "stress"]:
                same(math.fsum(float(r[k]) for r in matched), v["matched"][k])
                same(math.fsum(float(r[k]) for r in ledger), section[k])
            if mode in ["recover", "pivot", "reserve"]:
                receipts += check_arrivals(out, label, v, plans, tape, eligible)
                arrivals += 64
        report.update(
            controls=controls,
            ledgers=ledgers,
            pairs=pairs,
            receipts=receipts,
            arrivals=arrivals,
        )
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ["src", "extra", "training", "prior", "out", "audit"]:
        parser.add_argument(key, type=Path)
    x = parser.parse_args()
    report = verify(x.src, x.extra, x.training, x.prior, x.out)
    print(report)
    report["failed"] = {
        k: v["failed"]
        for k, v in json.loads((x.out / "results.json").read_text()).items()
    }
    with x.audit.open("x") as f:
        json.dump(report, f, indent=1)
