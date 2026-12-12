"""Decompose paper queue differences. This module only reads settled outcomes."""

import math
from collections import defaultdict
from statistics import median

from allocation import quality
from compare import export, loadcsv
from verify_minute import require, same


def direct(row, events, metric):
    # One local swap comparison only. Uncertain preserves incumbent, missed removes it.
    state = row["outcome"]
    if state == "uncertain":
        return 0.0
    require(state in ("confirmed", "missed"))
    old, new = (events.get(row[k]) for k in ("old", "new"))
    before = float(row["old_risk"]) * float(old[metric + "_r"]) if old else 0.0
    after = (
        float(row["risk"]) * float(new[metric + "_r"])
        if new and state == "confirmed"
        else 0.0
    )
    return after - before


def decompose(out, name, seq, events):
    samples = loadcsv(out / (name + "_arrivals.csv"))
    receipts = loadcsv(out / (name + "_receipts.csv"))
    ranking = {p.key: quality(p) for p in seq}
    by = defaultdict(list)
    for r in receipts:
        require(ranking[r["old"]] < ranking[r["new"]])
        by[r["seed"]].append(r)
    detail = []
    for s in samples:
        entries = by[s["seed"]]
        rec = {"seed": int(s["seed"])}
        for metric in ["net", "stress"]:
            delta = float(s["delayed_delta_" + metric])
            for tag in ("confirmed", "missed"):
                rec[tag + "_" + metric] = math.fsum(
                    direct(row, events, metric)
                    for row in entries
                    if row["outcome"] == tag
                )
            rec["other_" + metric] = (
                delta - rec["confirmed_" + metric] - rec["missed_" + metric]
            )
            rec["total_" + metric] = delta
            same(
                delta,
                math.fsum(
                    rec[k + "_" + metric] for k in ("confirmed", "missed", "other")
                ),
            )
        detail.append(rec)
    export(out / (name + "_components.csv"), detail)
    swaps = [r for r in receipts if r["outcome"] == "confirmed"]
    info = {
        "unique": len({(r["old"], r["new"]) for r in swaps}),
        "unique_requests": len({(r["old"], r["new"]) for r in receipts}),
        "new_fills": sum(r["new"] in events for r in swaps),
        "improved": sum(direct(r, events, "stress") > 1e-9 for r in swaps),
        "worsened": sum(direct(r, events, "stress") < -1e-9 for r in swaps),
    }
    for k in detail[0]:
        if k == "seed":
            continue
        values = [r[k] for r in detail]
        info[k] = math.fsum(values) / len(values)
        info["median_" + k] = median(values)
    return info
