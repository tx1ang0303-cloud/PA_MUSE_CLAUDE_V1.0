"""Independent expiry arithmetic, exposure timeline, fill/cost and shock budget checks."""

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np

from allocation import money
from balance_study import StudyTape
from breadth import limit as direction_limit
from compare import loadcsv
from floor_probe import readplan
from legs_verify import signals
from retention_verify import check_reserves, verify_clock
from safety import exposure, group
from stage_verify import path
from verify_minute import require, same
from window_order import CLOCKS, outcomes
from window_study import CASES, OLD, RULES, members, population


def capacity(a, t):
    i = a[:, 0].searchsorted(t)
    z = a[max(i - 15, 0) : i]
    if not np.array_equal(z[:, 0], np.arange(t - 900, t, 60)):
        return 0.0
    v = sorted(z[:, 5])
    if z[-1, 5] <= 0 or v[3] <= 0:
        return 0.0
    return min(v[7], v[1]) / 10


def check_clock(r, p, a, meta, history, stats):
    span = 14400 if p.market == "crypto" else 1800
    t = p.end
    i, j = np.searchsorted(a[:, 0], [t, t + span])
    require(np.array_equal(a[i - 15 : j, 0], np.arange(t - 900, t + span, 60)))
    z = [row for row in a[i:j] if row[5] > 0]
    d = p.side
    hit = next(
        (int(y[0]) for y in z if d * ((y[2] if d == 1 else y[3]) - p.entry) >= 0), 0
    )
    bad = next(
        (int(y[0]) for y in z if d * ((y[3] if d == 1 else y[2]) - p.stop) <= 0), 0
    )
    spec = meta[p.symbol]
    lot = money(spec["lotSz"])
    minimum = (
        math.ceil(money(spec["minSz"]) / lot)
        * lot
        * 2
        * money(p.entry)
        * money(spec["ctVal"])
        * money("1.001")
    )
    for clock in CLOCKS:
        h = history[clock][p.key]
        cap = float(r["volume_cap"])
        end = t + (900 if clock in ("prior", "cancel") else span)
        # Compare candidate endpoints by start of the last minute. A touch
        # inside the final open minute still counts against the parent.
        until = end
        reason = "expired"
        if clock not in ("prior", "bar") and bad and bad + 120 < until:
            reason = "invalid"
            until = bad + 120
        if hit and hit < until:
            until = hit + 60
            reason = (
                "missed"
                if clock == "checked" and hit > t and hit % 900 == 0
                else "trigger"
            )
        renewals = 0
        if clock == "checked":
            for tick in range(t + 960, until, 900):
                cap = min(cap, capacity(a, tick))
                if bad and bad < tick:
                    until = tick
                    reason = "invalid"
                    break
                if money(cap) < minimum:
                    until = tick
                    reason = "thin"
                    break
                renewals += 1
        same(h["cap"], cap)
        require(
            int(h["release"]) == until
            and h["reason"] == reason
            and int(h["renewals"]) == renewals
        )
        require(int(h["hit"]) == (hit if hit < until else 0))
        require(int(h["adverse"]) == (bad if bad < until else 0))
        stats["pending"] += 1
    if not hit:
        return False
    tick = money(spec["tickSz"])
    worst = math.floor((money(d) + money(".0005")) * money(p.entry) / tick) * tick
    return money(a[a[:, 0].searchsorted(hit), 1]) * d <= worst


def execute(table, tape, bank, history, stats):
    checked = set()
    for key, r in table.items():
        a, f = tape.prices(r["period"], r["symbol"])
        p = readplan(r)
        cap = capacity(a, p.end)
        same(cap, r["volume_cap"])
        if not cap:
            require(all(key not in h for h in history.values()))
            continue
        filled = check_clock(r, p, a, tape.meta, history, stats)

        def check(rule, e, plan, log):
            require(filled and e == bank[rule][key] and not e["missing"])
            require(e["entry_time"] == int(history["bar"][key]["hit"]))
            require(e["exit_end"] <= p.end + 72 * 3600 + 60 or e["zero"] > 0)
            tick = float(tape.meta[p.symbol]["tickSz"])
            verify_clock(rule, e, p, tick, a, f)
            path(dict(e, qty=1.0, net=e["unit"] * e["net_r"]), a, f, 1.0)
            require(all(p.side * (new - old) >= 0 for _, _, old, new, *_ in log))
            stats["marks"] += len(log)
            if rule == "reserve":
                stats["reserves"] += check_reserves(log, p, e, a, f)
            checked.add((rule, key))

        seen, events = outcomes(r, tape.meta, a, f, check)
        require(bool(events) == filled)
        if filled:
            require(("green" in events) == bool(int(r["abc"])))
    require(checked == {(k, i) for k, rows in bank.items() for i in rows})
    for k, v in bank.items():
        stats[k] = len(v)


def amounts(row, p, spec):
    q = money(row["qty"])
    require(q / 2 >= money(spec["minSz"]) and (q / 2) % money(spec["lotSz"]) == 0)
    units = float(q * money(spec["ctVal"]))
    d = p.side
    stop = p.stop - p.entry * d * 0.001
    same(row["margin"], p.entry * 1.001 * units)
    same(row["risk"], units * (d * (p.entry - stop) + 0.0014 * (p.entry + stop)))

    def loss(gap):
        sell = p.stop - d * p.entry * gap
        entry = p.entry * (1 + 0.0005 * d)
        return units * (d * (entry - sell) + 0.0019 * (entry + sell))

    return float(row["margin"]), float(row["risk"]), loss(0.01), loss(0.02)


def account(out, label, info, table, tape, bank, hist, stats, pools):
    parts = label.split("_")
    case, mode, clock = parts[:3]
    shock = len(parts) == 4

    def get(ext):
        return loadcsv(out / (label + ext + ".csv"))

    orders = get("_decisions")
    windows = get("_occupancy")
    trades = get("")
    fills = {r["key"]: r for r in trades}
    trace = {r["key"]: r for r in windows}
    require(len(fills) == len(trades) == info["account"]["fills"])
    require(
        len(trace)
        == len(orders)
        == len(windows)
        == len(set(x["key"] for x in orders))
        == info["account"]["reserved"]
    )
    require(set(fills) == {r["key"] for r in orders if int(r["filled"])})
    require([x["key"] for x in windows] == [x["key"] for x in orders])
    active = {}
    peak = 0
    cash = 500.0
    last = 0
    tests = [[], []]
    ledger = bank["green" if mode == "green" else "reserve"]
    for now, items in groupby(orders, lambda x: int(x["signal"])):
        require(now > last)
        last = now
        for k, v in list(active.items()):
            if int(trace[k]["until"]) <= now:
                cash += float(fills[k]["net"]) if k in fills else 0.0
                del active[k]
            elif k in fills and int(fills[k]["entry_time"]) < now:
                active[k] = v[:2] + (v[-1], v[-1])
        prev = None
        for r in items:
            k = r["key"]
            require(k in pools[case, mode])
            p = readplan(table[k])
            w = trace[k]
            require(
                now == p.end
                and r["symbol"] == p.symbol
                and int(r["score"]) == int(table[k]["quality"])
            )
            rank = (-int(r["score"]), p.symbol)
            require(prev is None or prev < rank)
            prev = rank
            require(all(w[f] == v for f, v in hist[clock][k].items()))
            same(r["capital"], cash)
            spec = tape.meta[p.symbol]
            initial = amounts(r, p, spec)
            final = amounts(w, p, spec)
            require(
                initial[0] <= min(cash * 0.18, float(table[k]["volume_cap"])) + 1e-8
                and initial[1] <= cash * 0.0025 + 1e-8
            )
            require(all(x <= y + 1e-10 for x, y in zip(final, initial)))
            for j in range(2):
                tests[j].append(initial[j + 2] / cash)
            if shock:
                require(initial[2] <= cash * 0.0025 + 1e-8)
            expected = ledger.get(k) if w["reason"] == "trigger" else None
            require((k in fills) == bool(expected))
            if expected:
                e = fills[k]
                require(
                    all(
                        e[f] == ("" if x is None else str(x))
                        for f, x in expected.items()
                    )
                )
                require(
                    e["entry_time"] == w["entry_time"] and e["exit_end"] == w["until"]
                )
                require(final[0] <= float(w["cap"]) + 1e-9)
                for f in ["qty", "risk", "margin"]:
                    same(w[f], e[f])
                for f in ["net", "stress"]:
                    same(e[f], float(e[f + "_r"]) * final[1])
            else:
                require(w["until"] == w["release"] and int(w["entry_time"]) == 0)
            bucket = exposure(p.market, p.symbol, p.side)
            state = table[k]["state"]
            lim = direction_limit(
                "neutral",
                bucket[1],
                int(state) if state and bucket[0] == p.market else None,
            )
            require(sum(v[1] == bucket for v in active.values()) < lim)
            active[k] = (group(p.symbol), bucket, initial, final)
        peak = max(peak, len(active))
        require(peak <= 5 and len(active) == len({v[0] for v in active.values()}))
        for i, rate in enumerate([0.90, 0.0125] + ([0.0125] if shock else [])):
            require(sum(v[2][i] for v in active.values()) <= rate * cash + 1e-8)
    for gap, values in zip(("0.01", "0.02"), tests):
        check = info["gaps"][gap]
        same(check["maximum"], max(values, default=0.0))
        require(check["above"] == sum(v > 0.0025 + 1e-10 for v in values))
    require(peak == info["account"]["peak_slots"])
    t = info["sections"]["total"]
    require(len(trades) == t["n"])
    for key in ("net", "stress", "risk", "red", "ambiguous"):
        same(t[key], math.fsum(float(e[key]) for e in trades))
    same(
        info["waiting_minutes"],
        sum(
            (int(w["release"]) - int(d["signal"])) // 60
            for d, w in zip(orders, windows)
        ),
    )
    stats["accounts"] += 1
    stats["sized"] += int(shock)
    stats["orders"] += len(orders)
    stats["fills"] += len(trades)
    stats["peak"] = max(peak, stats["peak"])


def verify(src, prior, out):
    rows = loadcsv(src / "plans.csv")
    table = {r["key"]: r for r in rows}
    require(len(table) == len(rows))
    pools = {
        (c, m): {x["key"] for x in members(population(rows, c), m)}
        for c in CASES
        for m in RULES
    }
    hist = {
        k: {r["key"]: r for r in loadcsv(out / (k + "_pending.csv"))} for k in CLOCKS
    }
    bank = json.loads((out / "events.json").read_text())
    stats = Counter()
    result = json.loads((out / "results.json").read_text())
    expected = {f"{c}_{m}_{k}" for c in CASES for m in RULES for k in CLOCKS}
    expected.update(
        f"{c}_{m}_{k}_shock"
        for c in ["2024", "2025", "all", "whole", "back", "H26", "I26"]
        for m in RULES
        for k in ("prior", "checked")
    )
    require(expected == set(result))
    with StudyTape(src) as tape:
        tape.prices = lru_cache(maxsize=None)(tape._fetch)
        signals(src, tape, table, stats)
        execute(table, tape, bank, hist, stats)
        for name, info in result.items():
            case, mode, clock, *addon = name.split("_")
            if case in OLD and clock == "prior" and not addon:
                for suffix in [".csv", "_decisions.csv"]:
                    require(
                        (prior / (case + "_" + mode + suffix)).read_bytes()
                        == (out / (name + suffix)).read_bytes()
                    )
                stats["baseline"] += 1
            account(out, name, info, table, tape, bank, hist, stats, pools)
    return dict(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "prev", "out", "report"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    result = verify(a.src, a.prev, a.out)
    print(result)
    with a.report.open("x") as f:
        json.dump(result, f, indent=1)
