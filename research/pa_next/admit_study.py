"""Account study and matched deletion attribution under a frozen admission rule."""

import argparse
import json
import math
from pathlib import Path

from admit import CASES, NEW, POOLS, RULES, CheckCapacity, dates, grade, selector
from compare import export, loadcsv
from edge_queue import study as queue_study
from edge_study import study
from swing_study import weekly
from verify_minute import same


def label(c, p, r="reserve"):
    return f"{c}_{p}_{r}_shock"


def delta(start, end, before, after):
    old = {r["key"]: r for r in before}
    new = {r["key"]: r for r in after}
    changes = []
    for key in sorted(set(old) | set(new)):
        item = dict(signal=int((old.get(key) or new[key])["signal"]))
        for field in ("net", "stress"):
            item[field] = float(new.get(key, {}).get(field, 0)) - float(
                old.get(key, {}).get(field, 0)
            )
        item["type"] = (
            "added" if key not in old else "removed" if key not in new else "shared"
        )
        changes.append(item)
    metrics = weekly(changes, start, end)
    for kind in ("added", "removed", "shared", "total"):
        z = [r["stress"] for r in changes if kind == "total" or r["type"] == kind]
        metrics[kind] = dict(
            n=len(z),
            gain=math.fsum(x for x in z if x > 0),
            loss=math.fsum(x for x in z if x < 0),
            delta=math.fsum(z),
        )
    return metrics


def acceptance(c, a, b, paired):
    base = a["sections"]["total"]
    x = b["sections"]["total"]

    def rate(z):
        return z["red"] / z["peak"] if z["peak"] else None

    checks = {
        "sample": x["n"] >= 30,
        "stress": min(x["stress"], b["fees"]["14"]["net"]) > 0,
        "cost19": min(x["extra_cost"], b["fees"]["19"]["net"]) > 0,
        "without_best": b["fees"]["14"]["excluding_best"] > 0,
        "drawdown": b["intraday"]["dd"] < a["intraday"]["dd"],
        "giveback": x["giveback"] <= base["giveback"],
        "peak_losses": x["red"] <= base["red"],
        "rate": bool(x["peak"] and base["peak"] and rate(x) <= rate(base)),
        "improved": x["stress"] > base["stress"],
        "paired": paired["weeks"] >= 2 and paired["stress_interval"][0] > 0,
        "liquidity": b["above_tenth"] == 0,
        "risk": not (
            b["gaps"]["0.01"]["above"]
            or x["overruns"]
            or x["breaches"]
            or b["account"]["peak_slots"] > 5
        ),
    }
    for k in ["crypto"] + (["stock"] if c in ("whole", "recent") else []):
        checks[k] = b["sections"][k]["stress"] > 0
    return [k for k, v in checks.items() if not v]


def report(out):
    info = json.loads((out / "results.json").read_text())
    changes = {}

    def read(name):
        return loadcsv(out / (name + ".csv"))

    for c in CASES:
        _, start, end = dates(c)
        for rule in RULES:
            base = label(c, "pooled", rule)
            before = read(base)
            for p in POOLS:
                name = label(c, p, rule)
                current = info[name]
                paired = delta(start, end, before, read(name))
                same(
                    paired["total"]["delta"],
                    current["sections"]["total"]["stress"]
                    - info[base]["sections"]["total"]["stress"],
                )
                changes[name] = dict(
                    vs_raw=paired,
                    failed=acceptance(c, info[base], current, paired)
                    if p == "focus" and rule == "reserve"
                    else None,
                )
    result = dict(
        primary={c: changes[label(c, "focus")]["failed"] for c in NEW},
        history={
            c: changes[label(c, "focus")]["failed"] for c in CASES if c not in NEW
        },
        unverified=["depth", "actual_receipts", "partial_fills", "prospective_trading"],
        accounts=changes,
    )
    (out / "admissions.json").write_text(json.dumps(result, allow_nan=False, indent=1))


def simulate(src, out, queue):
    decisions = grade(src, loadcsv(src / "plans.csv"))
    select = selector(decisions)
    study(
        src,
        out,
        cases=CASES,
        pools=POOLS,
        rules=RULES,
        calendar=dates,
        select=select,
        decorate=lambda *_: None,
    )
    export(out / "decisions.csv", [x.export() for x in decisions.values()])
    report(out)
    queue_study(
        src,
        out,
        queue,
        cases=CASES,
        calendar=dates,
        select=select,
        pool="focus",
        delay_type=CheckCapacity,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "out", "queue"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    simulate(a.src, a.out, a.queue)
