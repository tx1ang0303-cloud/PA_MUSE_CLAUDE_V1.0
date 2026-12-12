"""Rebuild paper positions, account marks, and paired arrival tests from the portable set."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

from account import run
from allocation import SplitPlan, quality, split_rooms
from archive import utc
from breadth import limit
from channel import span
from compare import export, loadcsv
from december import CUT, START
from floor_probe import readplan
from paper_delay import PaperDelay
from queue_probe import arrivals, paired
from regime_study import replay
from safety import exposure
from stage_verify import equity
from swing_study import cash_cap, weekly
from verify_minute import audit, require, same

RULES = ("room", "halves", "floor")
SETS = ("2025", "2026", "D25", "D26", "E26", "expanded", "recent")


def choose_rows(rows, label):
    yr = (
        "2025"
        if label in ("2025", "D25")
        else "recent"
        if label == "recent"
        else "2026"
    )
    for r in rows:
        if r["period"] != yr:
            continue
        if label[0] in "DE" and r["cohort"] != label[0]:
            continue
        if label in ("2025", "2026") and r["cohort"] == "E":
            continue
        yield r


def ranking(r, mode):
    p = readplan(r)
    if mode == "room":
        return p
    if mode not in RULES:
        raise ValueError("invalid method")
    return SplitPlan(**asdict(p), partial=float(r["partial"]), gate=mode == "floor")


def prepare(rows, mode):
    seq = []
    guards = {}
    caps = {}
    for r in rows:
        p = ranking(r, mode)
        if not quality(p):
            continue
        seq.append(p)
        caps[p.key] = float(r["volume_cap"])
        market, d = exposure(p.market, p.symbol, p.side)
        state = int(r["state"]) if market == p.market and r["state"] else None
        key = p.end, market, d
        n = limit("neutral", d, state)
        require(guards.get(key, n) == n)
        guards[key] = n
    return seq, caps, guards


def summary(rows, start, end):
    s = dict(n=len(rows))
    for k in ("net", "stress", "risk"):
        s[k] = math.fsum(r[k] for r in rows)
    s.update(weekly(rows, start, end))
    s.update(
        extra_cost=math.fsum(
            r["stress"] - r["risk"] * r["cost_r"] * 5 / 7 for r in rows
        ),
        giveback=math.fsum(r["giveback_r"] * r["risk"] for r in rows),
        peak=sum(r["peak_r"] > 0 for r in rows),
        red=sum(r["red"] for r in rows),
        peak_one=sum(r["peak_r"] >= 1 for r in rows),
        one_red=sum(r["peak_r"] >= 1 and r["net"] < 0 for r in rows),
        scale=sum(r["first"] > 0 for r in rows),
        first_red=sum(r["first"] > 0 and r["net"] < 0 for r in rows),
        breaches=sum(
            r["floor_r"] is not None and r["stress_r"] < r["floor_r"] - 1e-9
            for r in rows
        ),
        overruns=sum(bool(r["overrun"] or r["stress_overrun"]) for r in rows),
        missing=sum(bool(r["missing"]) for r in rows),
        over_volume=sum(r["participation"] > 1 for r in rows),
        above_tenth=sum(r["participation"] > 0.1 for r in rows),
        ambiguous=sum(r["ambiguous"] for r in rows),
    )
    s["fail"] = [
        k
        for k in (
            "breaches",
            "overruns",
            "missing",
            "over_volume",
            "red",
            "one_red",
            "first_red",
        )
        if s[k]
    ]
    if s["n"] < 30:
        s["fail"].append("sample")
    if min(s["net"], s["stress"]) <= 0:
        s["fail"].append("net")
    if min(s["interval"][0], s["stress_interval"][0]) <= 0:
        s["fail"].append("interval")
    return s


def window(label):
    if label == "recent":
        return [START, CUT]
    year = 2025 if label in ("2025", "D25") else 2026
    return [
        utc(f"{year}-{m:02d}-01") // 1000
        for m in ([2, 7] if year == 2025 else [2, 5, 7, 9])
    ] + [span(year)[1]]


def groups(label, rows):
    w = window(label)
    sections = {"total": summary(rows, w[0], w[-1])}
    for m in ["crypto"] + ([] if label in ("2025", "D25") else ["stock"]):
        sections[m] = summary([r for r in rows if r["market"] == m], w[0], w[-1])
    for i, (a, b) in enumerate(zip(w, w[1:])):
        sections["b" + str(i + 1)] = summary(
            [r for r in rows if a <= r["signal"] < b], a, b
        )
    return sections


def permutations(out, label, seq, meta, paths, caps, guards, delay):
    sims = [paired(seq, meta, paths, caps, i, side_limits=guards) for i in range(64)]
    receipts = []
    for item in sims:
        delay.log.clear()
        t, d, c, n = run(
            arrivals(seq, item["seed"]),
            meta,
            lambda p: paths.get(p.key),
            "bounded",
            caps=caps,
            input_order=True,
            side_limits=guards,
            delay=delay,
        )
        require(
            n["peak_slots"] <= 5
            and n["swaps"] == n.get("confirmed", 0)
            and n.get("requests", 0)
            == sum(n.get(k, 0) for k in ("confirmed", "uncertain", "missed"))
        )
        require(
            all(
                x["weak"] < x["strong"]
                and x["new_risk"] <= x["old_risk"]
                and x["new_margin"] <= x["old_margin"]
                for x in c
            )
        )
        receipts.extend(dict(seed=item["seed"], **e) for e in delay.log)
        for k in ("requests", "uncertain", "missed", "confirmed", "late_ineligible"):
            item[k] = n.get(k, 0)
        for k in ("net", "stress"):
            item["delayed_" + k] = math.fsum(e[k] for e in t)
            item["delayed_delta_" + k] = item["delayed_" + k] - item["fifo_" + k]
        if not item["seed"]:
            trace = label + "_delay"
            for suff, records in [("", t), ("_decisions", d), ("_changes", c)]:
                export(out / (trace + suff + ".csv"), records)
            audit(
                out,
                trace,
                dict(account=n, sections=dict(total=dict(net=item["delayed_net"]))),
                meta,
            )
    export(out / (label + "_arrivals.csv"), sims)
    export(out / (label + "_receipts.csv"), receipts)
    return {
        "median_net": median(r["delta_net"] for r in sims),
        "median_stress": median(r["delta_stress"] for r in sims),
        "positive": sum(r["delta_net"] > 1e-9 for r in sims),
        "negative": sum(r["delta_net"] < -1e-9 for r in sims),
        "changes": sum(r["bounded_swaps"] for r in sims),
        "delay_net": median(r["delayed_delta_net"] for r in sims),
        "delay_stress": median(r["delayed_delta_stress"] for r in sims),
        "delay_positive": sum(r["delayed_delta_net"] > 1e-9 for r in sims),
        "delay_negative": sum(r["delayed_delta_net"] < -1e-9 for r in sims),
        **{
            k: sum(r[k] for r in sims)
            for k in ("requests", "uncertain", "missed", "confirmed", "late_ineligible")
        },
    }


def study_job(task):
    source, out, label, mode = task
    name = label + "_" + mode
    year = 2025 if label in ("2025", "D25") else 2026
    rows = list(choose_rows(loadcsv(source / "plans.csv"), label))
    meta = json.loads((source / "specs.json").read_text())
    seq, caps, guards = prepare(rows, mode)
    data = json.loads((out / "paths.json").read_text())
    paths = {k: v for k, v in data.items() if k in caps}
    events, decisions, changes, counts = run(
        seq, meta, lambda p: paths.get(p.key), "batch", caps=caps, side_limits=guards
    )
    require(not changes)
    for e in events:
        e["participation"] = (
            e["qty"] * float(meta[e["symbol"]]["ctVal"]) * e["entry"] / e["turnover"]
        )
    export(out / (name + ".csv"), events)
    export(out / (name + "_decisions.csv"), decisions)
    info = dict(account=counts, sections=groups(label, events))
    info["audit"] = audit(out, name, info, meta)
    period = rows[0]["period"]
    with np.load(source / "minutes.npz") as tape:

        @lru_cache(maxsize=56)
        def prices(y, s):
            key = period + "_" + s
            return tape[key], tape[key + "_rates"]

        curve, days = equity(year, events, meta, prices, name)
        delay = PaperDelay(seq, lambda s: prices(year, s)[0])
        info["intraday"] = curve
        export(
            out / (name + "_daily.csv"),
            [d for d in days if d["day"] >= window(label)[0]],
        )
    print(
        name,
        len(events),
        round(curve["net"], 3),
        round(info["sections"]["total"]["stress"], 3),
        flush=True,
    )
    # Save a fully auditable paired trace in addition to the 64 order permutations.
    for policy in ("fifo", "bounded"):
        trace = name + "_" + policy
        t, d, c, n = run(
            arrivals(seq, 0),
            meta,
            lambda p: paths.get(p.key),
            policy,
            caps=caps,
            input_order=True,
            side_limits=guards,
        )
        for suff, records in [("", t), ("_decisions", d), ("_changes", c)]:
            export(out / (trace + suff + ".csv"), records)
        record = dict(
            account=n, sections=dict(total=dict(net=math.fsum(r["net"] for r in t)))
        )
        info[policy] = audit(out, trace, record, meta)
    info["arrivals"] = permutations(out, name, seq, meta, paths, caps, guards, delay)
    return name, info


def paths_for(source, out):
    meta = json.loads((source / "specs.json").read_text())
    rows = loadcsv(source / "plans.csv")
    require(rows and len(rows) == len({r["key"] for r in rows}))
    hold = {r["symbol"] for r in rows if r["cohort"] == "D"}
    paths = {}
    table = []
    with np.load(source / "minutes.npz") as tape:

        @lru_cache(maxsize=96)
        def data(k):
            return tape[k], tape[k + "_rates"]

        for r in sorted(rows, key=lambda r: (r["period"], r["symbol"], int(r["end"]))):
            p = readplan(r)
            a, f = data(r["period"] + "_" + p.symbol)
            same(cash_cap(a, p.end), r["volume_cap"])
            e = replay(p, r, meta, hold, a, f)
            if e:
                paths[p.key] = e
            leg = split_rooms(ranking(r, "halves"))
            table.append(
                dict(
                    key=p.key,
                    period=r["period"],
                    cohort=r["cohort"],
                    market=p.market,
                    first_r=float(leg[0]),
                    last_r=float(leg[1]),
                    **{k: quality(ranking(r, k)) for k in RULES},
                )
            )
    export(out / "scores.csv", table)
    (out / "paths.json").write_text(json.dumps(paths, allow_nan=False))


def study(source, out, jobs):
    out.mkdir()
    paths_for(source, out)
    tasks = [(source, out, label, mode) for label in SETS for mode in RULES]
    with ProcessPoolExecutor(jobs) as pool:
        results = dict(pool.map(study_job, tasks))
    for name, v in results.items():
        fail = [k for k, s in v["sections"].items() if s["fail"]]
        if v["arrivals"]["median_net"] <= 0:
            fail.append("replacement")
        if v["arrivals"]["delay_net"] <= 0:
            fail.append("delayed_replacement")
        if (
            v["sections"]["total"]["stress"]
            < results[name.rsplit("_", 1)[0] + "_room"]["sections"]["total"]["stress"]
            - 1e-9
        ):
            fail.append("stress_decline")
        v["failed"] = fail + ["depth_unverified"]
    (out / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    study(args.inputs, args.out, args.jobs)
