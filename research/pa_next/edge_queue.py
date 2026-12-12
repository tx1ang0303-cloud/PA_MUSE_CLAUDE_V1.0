"""Exploratory PA25 pending-order replay, separated from the predeclared exit test."""

import argparse
import json
import math
from collections import Counter
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import median

from account import run
from allocation import quality
from balance_study import StudyTape
from compare import export, loadcsv
from edge_budget import shock_rate
from edge_study import CASES, clock, matches
from legs_queue import check_amounts
from liquid_study import Delay
from payoff_study import prepare
from queue_probe import arrivals
from verify_minute import audit, require
from window_verify import amounts


def book(decisions, trades, plans, meta):
    until = {e["key"]: e["exit_end"] for e in trades}
    active = {}
    for now, block in groupby(decisions, lambda r: r["signal"]):
        active = {k: v for k, v in active.items() if v[0] > now}
        for row in block:
            key = row["key"]
            p = plans[key]
            cash = row["capital"]
            loss = amounts(row, p, meta[p.symbol])[2]
            require(loss <= cash * 0.0025 + 1e-9)
            active[key] = (until.get(key, p.expiry), loss)
        require(
            len(active) <= 5
            and sum(v[1] for v in active.values()) <= cash * 0.0125 + 1e-8
        )


def study(
    src,
    main,
    out,
    *,
    cases=CASES,
    calendar=clock,
    select=matches,
    pool="pooled",
    delay_type=Delay,
):
    out.mkdir()
    rows = loadcsv(src / "plans.csv")
    ledger = json.loads((main / "events.json").read_text())["reserve"]
    pending = {r["key"]: r for r in loadcsv(main / "pending.csv")}
    results = {}
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for case in cases:
            y = calendar(case)[0]
            seq, caps, guards = prepare(
                [r for r in rows if select(r, case, pool)], "floor"
            )
            plans = {p.key: p for p in seq}
            delay = delay_type(seq, lambda s: tape.prices(y, s)[0])
            logs = []
            data = []
            batch = loadcsv(main / (case + "_" + pool + "_reserve_shock.csv"))
            sorted_stress = math.fsum(float(e["stress"]) for e in batch)
            for seed in range(16):
                order = arrivals(seq, seed)
                delay.log.clear()
                z = dict(seed=seed, batch=sorted_stress)
                for policy in ("fifo", "bounded"):
                    swap = policy == "bounded"
                    trades, decisions, changes, c = run(
                        order,
                        tape.meta,
                        lambda p: ledger.get(p.key),
                        policy,
                        caps=caps,
                        side_limits=guards,
                        input_order=True,
                        delay=delay if swap else None,
                        dual=swap,
                        shock=True,
                    )
                    name = f"{case}_{seed}_{policy}"
                    net = math.fsum(r["net"] for r in trades)
                    z[policy] = math.fsum(r["stress"] for r in trades)
                    z[policy + "_n"] = len(trades)
                    z[policy + "_peak"] = c["peak_slots"]
                    require(
                        c["swaps"] == c.get("confirmed", 0) and c["peak_slots"] <= 5
                    )
                    book(decisions, trades, plans, tape.meta)
                    for suffix, table in [
                        ("", trades),
                        ("_decisions", decisions),
                        ("_changes", changes),
                    ]:
                        export(out / (name + suffix + ".csv"), table)
                    audit(
                        out,
                        name,
                        dict(account=c, sections=dict(total=dict(net=net))),
                        tape.meta,
                    )
                z.update(
                    delta=z["bounded"] - z["fifo"],
                    vs_batch=z["bounded"] - sorted_stress,
                )
                for r in delay.log:
                    old, new = plans[r["old"]], plans[r["new"]]
                    ack = r["ack"]

                    def first(p):
                        return int(pending[p.key]["hit"]) or p.expiry

                    require(
                        quality(new) > quality(old) > 0
                        and old.end == new.end
                        and old.end <= r["start"] <= min(first(old), first(new))
                    )
                    require(r["start"] + 60 == ack < old.expiry)
                    require((first(old) < ack) == (r["outcome"] == "uncertain"))
                    if r["outcome"] == "confirmed":
                        require(first(new) >= ack)
                    for k in ("risk", "margin"):
                        require(0 <= r[k] <= r["request_" + k] <= r["old_" + k])
                    before = shock_rate(old, 0.01) * r["old_margin"]
                    after = shock_rate(new, 0.01) * r["request_margin"]
                    require(after <= before + 1e-10)
                    logs.append(
                        dict(
                            seed=seed,
                            old_score=quality(old),
                            new_score=quality(new),
                            old_shock=before,
                            proposed_shock=after,
                            **r,
                        )
                    )
                for event in ("confirmed", "missed", "uncertain"):
                    z[event] = sum(x["outcome"] == event for x in delay.log)
                    require(z[event] == c.get(event, 0))
                data.append(z)
            require(not any(check_amounts(logs, seq).values()))
            export(out / (case + "_receipts.csv"), logs)
            export(out / (case + "_arrivals.csv"), data)
            results[case] = dict(
                requests=len(logs),
                outcomes=Counter(r["outcome"] for r in logs),
                batch=sorted_stress,
                peak_slots=max(r["bounded_peak"] for r in data),
                medians={
                    k: median(r[k] for r in data)
                    for k in ("fifo", "bounded", "delta", "vs_batch")
                },
                better=sum(r["delta"] > 1e-9 for r in data),
                worse=sum(r["delta"] < -1e-9 for r in data),
                min_delta=min(r["delta"] for r in data),
                max_delta=max(r["delta"] for r in data),
            )
            print(case, len(logs), flush=True)
    (out / "queue.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ("src", "main", "out"):
        cli.add_argument(name, type=Path)
    a = cli.parse_args()
    study(a.src, a.main, a.out)
