"""Independent clock, population, threshold and direction audit for all simulations."""

import argparse
import hashlib
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np

from account import amounts
from archive import HERE
from calendar_study import ASOF, frozen, grade, raw_set, saved
from channel import period, plans
from compare import loadcsv
from december import CUT, END, JOIN, START
from floor_probe import readplan
from regime_study import caches, layout, locked
from stage_rank import inputs
from swing_study import cash_cap
from verify_minute import audit, require, same
from waves import sessions


def count_votes(b, market):
    # Rebuild period candles directly from completed 15-minute bars.
    stock = market == "stock"
    k, n = (2, 13) if stock else (16, 18)
    start = np.flatnonzero(b[:, 0] % (900 * k) == 0)
    start = start[start + k <= len(b)]
    x = b[start[:, None] + np.arange(k)]
    x = x[(x[:, -1, 0] - x[:, 0, 0]) == 900 * (k - 1)]
    if stock:
        calendar = sessions()
        x = x[[t in calendar for t in x[:, 0, 0]]]
        seq = np.array([calendar[t][1] // 2 for t in x[:, 0, 0]])
    else:
        seq = x[:, 0, 0] // (k * 900)
    valid = x[:, :, 5] > 0
    active = valid.any(axis=1)
    valid[~active, 0] = True
    hi = np.where(valid, x[:, :, 2], -np.inf).max(axis=1)
    lo = np.where(valid, x[:, :, 3], np.inf).min(axis=1)
    close = x[np.arange(len(x)), k - 1 - valid[:, ::-1].argmax(axis=1), 4]
    for i in range(n, len(x)):
        if seq[i] - seq[i - n] != n or not active[i] or not active[i - 4]:
            continue
        h = max(hi[i - n : i])
        l = min(lo[i - n : i])
        if h > l:
            mid = (Decimal(str(h)) + Decimal(str(l))) / 2
            mark = Decimal(str(close[i]))
            yield (
                int(x[i, -1, 0]) + 900,
                int(mark.compare(mid)),
                int(np.sign(close[i] - close[i - 4])),
            )


def check_breadth(args, raw, hist, new):
    known = set()
    for f in ("products", "confirmation"):
        known.update(json.loads((HERE / (f + ".json")).read_text()))
    known -= set("SOXS SOXL TQQQ SQQQ".split())
    raw_counts = defaultdict(lambda: [0] * 5)
    for y, s, m, _, folder, *_ in caches(args)[2]:
        if s not in known or y < 2025:
            continue
        if y == 2025:
            with np.load(folder / (s + ".npz")) as d:
                b = d["bars"]
        else:
            b = raw[s][2]
        for t, u, v in count_votes(b, m):
            if t >= CUT:
                continue
            vals = raw_counts[t, m]
            vals[0] += 1
            vals[1] += int(u == 1)
            vals[2] += int(u == -1)
            vals[3] += int(v == 1)
            vals[4] += int(v == -1)
    states = {}
    for source in [hist / "breadth.csv", new / "context.csv"]:
        for r in loadcsv(source):
            k = (int(r["stamp"]), r["market"])
            values = [
                int(r[q]) for q in ("count", "above", "below", "advancing", "declining")
            ]
            require(raw_counts[k] == values)
            n, a, b, c, d = values
            state = (
                None
                if n < 12
                else (
                    1
                    if a / n >= 2 / 3 and c / n > 0.5
                    else -1
                    if b / n >= 2 / 3 and d / n > 0.5
                    else 0
                )
            )
            require((str(state) if state is not None else "") == r["state"])
            states[k] = state
    require(set(states) == set(raw_counts))
    return states


def check_slots(folder, label, plans_by_key, states, metric, meta):
    mode = label.split("_")[-1]
    filled = {e["key"]: int(e["exit_end"]) for e in loadcsv(folder / (label + ".csv"))}
    orders = loadcsv(folder / (label + "_decisions.csv"))
    active = {}
    for r in orders:
        k = r["key"]
        p = plans_by_key[k]
        t = int(r["signal"])
        require(p.end == t and p.symbol == r["symbol"] and t < p.expiry)
        active = {id: v for id, v in active.items() if v[0] > t}
        proxy = "other" if p.symbol in {"TMF", "UVXY", "USO"} else p.market
        d = -p.side if p.symbol in {"SQQQ", "SOXS"} else p.side
        bias = states.get((t, proxy))
        cap = 5
        if mode not in ("reference", "static"):
            require(bias is not None)
            if mode in ("filter", "primary"):
                require(bias * d >= 0)
            if (mode in ("dynamic", "primary") and bias * d <= 0) or (
                mode == "neutral" and not bias
            ):
                cap = 2
        if mode == "static":
            cap = 2
        require(
            len(active) < 5 and sum(v[1:] == (proxy, d) for v in active.values()) < cap
        )
        active[k] = (filled.get(k, p.expiry), proxy, d)
    require(audit(folder, label, metric, meta) == metric["audit"])
    return len(orders)


def check_signals(args, folder, cache, raw, src, meta):
    rows = loadcsv(folder / "scores.csv")
    assigned = defaultdict(list)
    for r in rows:
        assigned[r["symbol"]].append(r)
    models = frozen(args)
    eligible = 0
    for s, signals in assigned.items():
        m, _, b, f = raw[s]
        a = np.load(src[s] / (s + ".npy"), mmap_mode="r")
        rates = np.r_[f, saved(cache / "signals", s, 0, JOIN, END)]
        for r in signals:
            p = readplan(r)
            t = p.end
            require(START <= t < CUT and int(r["asof"]) == ASOF)
            z = b[b[:, 0] < t]
            bygone = plans(z, s, m, meta[s], 2026, research_end=CUT)
            require(bygone and bygone[-1].plan == p)
            g = bygone[-1]
            same(r["partial"], g.partial)
            same(r["edge"], g.edge)
            v = (
                saved(cache / "signals", s, 60, t - 900, t)
                if t > JOIN
                else a[a[:, 0] < t]
            )
            bound = cash_cap(v, t)
            same(bound, r["volume_cap"])
            if not amounts(p, meta[s], 500.0, notional=bound):
                require(int(r["rating"]) == 0 and not int(r["eligible"]))
                continue
            bars = period(z, m == "stock")[["end", "o", "h", "l", "c", "v"]].to_numpy()
            features = inputs(g, bars, rates[rates[:, 0] < t], bound)
            if not features:
                require(int(r["rating"]) == 0 and not int(r["eligible"]))
                continue
            eligible += 1
            val, se, rating = grade(models[m], p, features)
            same(val, r["estimate"])
            same(se, r["error"])
            require(int(r["rating"]) == rating and int(r["eligible"]) == 1)
    return rows, eligible


def evidence(args, intervals, cache, hist, new, output):
    raw, src, meta, _, overlap = raw_set(args, intervals)
    require(all(x["price"] == x["turnover"] == 0 for x in overlap))
    checks = 0
    for directory in [intervals, cache / "signals", cache / "prices"]:
        entries = (directory / "checks.txt").read_text().splitlines()
        for line in entries:
            name, digest = line.split()
            require(
                Path(name).name == name
                and hashlib.sha256((directory / name).read_bytes()).hexdigest()
                == digest
            )
            checks += 1
    states = check_breadth(args, raw, hist, new)
    recent, n = check_signals(args, new, cache, raw, src, meta)
    selected = [r for r in recent if int(r["rating"]) > 0]
    plans_by_key = {r["key"]: readplan(r) for r in locked(args) + selected}
    results = dict(
        checked_files=checks,
        context_clocks=len(states),
        recent_signals=len(recent),
        eligible=n,
        passed=len(selected),
        portfolios=0,
        reservations=0,
        failures={},
    )
    for folder in (hist, new):
        for label, summary in json.loads((folder / "results.json").read_text()).items():
            results["reservations"] += check_slots(
                folder, label, plans_by_key, states, summary, meta
            )
            results["portfolios"] += 1
            fail = set(summary["failed"])
            fail.add("unverified_depth")
            if summary["sections"]["total"].get("peak_one_red"):
                fail.add("reversal_above_one_R")
            if summary["sections"]["total"].get("red"):
                fail.add("positive_to_negative")
            results["failures"][label] = sorted(fail)
    with output.open("x") as f:
        json.dump(results, f, indent=1)
    print({k: v for k, v in results.items() if k != "failures"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("paths", "intervals", "cache", "historic", "recent", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    evidence(
        layout(args.paths),
        args.intervals,
        args.cache,
        args.historic,
        args.recent,
        args.output,
    )
