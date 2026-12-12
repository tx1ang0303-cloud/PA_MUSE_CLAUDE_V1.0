"""Read back persisted accounts and evaluate all prespecified gates. Never approves live use."""

import json
import math
from collections import Counter
from pathlib import Path

from account import amounts
from chain_queue import audit, prices, shock
from chain_study import MAIN, cohorts, iso, load
from compare import loadcsv
from edge_budget import shock_rate
from verify_minute import require, same


def review(src, bank, full, queue):
    periods, pending, events, pools = load(src, bank)
    results = json.loads((full / "summary.json").read_text())
    starts = loadcsv(full / "starts.csv")
    summaries = json.loads((queue / "summary.json").read_text())
    spec = json.loads((src / "specs.json").read_text())
    read = lambda name, kind: loadcsv(full / (name + "_" + kind + ".csv"))
    require(len(results) == 24 and len(starts) == 9 * len(cohorts()))
    for name, s in results.items():
        trades = read(name, "trades")
        records = read(name, "book")
        require(len(trades) == s["n"] and s["counts"]["peak_slots"] <= 5)
        same(math.fsum(float(t["net"]) for t in trades), s["net"])
        same(math.fsum(float(r["change"]) for r in records), s["net"])
        same(float(read(name, "curve")[-1]["nav"]), 500 + s["net"])
        require(s["max_single"] <= 0.0025000001 and s["max_total"] <= 0.0125000001)
        require({e["key"] for e in trades} == {e["key"] for e in records})
    for pool, summary in summaries.items():
        plans = {p.key: p for p in pools[pool][0]}
        logs = loadcsv(queue / (pool + ".csv"))
        require(len(logs) == summary["requests"])
        require(Counter(e["outcome"] for e in logs) == summary["outcomes"])
        for row in logs:
            for k in ("start", "ack"):
                row[k] = int(row[k])
            for prefix in ("", "old_", "request_"):
                for k in ("risk", "margin"):
                    row[prefix + k] = float(row[prefix + k])
            audit(row, plans, pending)
        if pool == "focus":
            same(summary["baseline_net"], results["focus_staged_floor_book_14"]["net"])
            r = next(v for v in logs if v["outcome"] == "confirmed")
            example = {}
            for k, prefix in [("old", "old_"), ("new", "")]:
                p = plans[r[k]]
                example[k] = dict(
                    key=p.key,
                    score=r[k + "_score"],
                    cash=prices(p, r[prefix + "risk"], 14),
                    loss=shock(p, r[prefix + "margin"], 0.02),
                )
    eligible = {}
    for policy in ("protect", "fixed", "floor"):
        names = [f"focus_staged_{policy}_book_{bp}" for bp in [7, 14, 19]]
        main = results[names[1]]
        tests = {}
        for bp in ("7", "14", "19"):
            same_start = [v for v in starts if v["fee"] == bp and v["policy"] == policy]
            require([v["start"] for v in same_start] == list(map(iso, cohorts())))
            s = results["focus_staged_" + policy + "_book_" + bp]
            same(s["net"], same_start[0]["net"])
            tests[bp] = dict(
                positive=sum(float(v["net"]) > 0 for v in same_start),
                breaches=sum(int(v["breaches"]) for v in same_start),
                worst=min(float(v["net"]) for v in same_start),
            )
        checks = dict(
            all_costs=all(results[x]["net"] > 0 for x in names),
            both_markets=all(
                v["net"] > 0 and v["excluding_best"] > 0
                for v in main["markets"].values()
            ),
            all_starts=tests["14"]["positive"] == len(cohorts()),
            lower_bound=main["lower"] > 0,
            limits=all(z["breaches"] == 0 for z in tests.values()),
        )
        eligible[policy] = dict(
            checks=checks, passed=all(checks.values()), starts=tests
        )
    plans = {p.key: p for p in pools["focus"][0]}
    levels = {int(r["time"]): r for r in read(MAIN, "limits")}

    def fills(name):
        return {r["key"]: float(r["net"]) for r in read(name, "trades")}

    a = fills(MAIN)
    fixed = "focus_staged_fixed_book_14"
    b = fills(fixed)
    common = sorted(a.keys() & b.keys())
    extra = sorted(b.keys() - a.keys())
    missing = []
    for k in extra:
        p = plans[k]
        z = levels[p.end]
        if not amounts(
            p,
            spec[p.symbol],
            float(z["cash"]),
            notional=float(z["per_slot"]) / shock_rate(p, 0.02),
        ):
            missing.append(k)
    delta = dict(
        shared=len(common),
        weight=math.fsum(b[k] - a[k] for k in common),
        fixed_extra=len(extra),
        extra_net=math.fsum(b[k] for k in extra),
        below_min=len(missing),
        step_only=math.fsum(a[k] for k in a.keys() - b.keys()),
    )
    same(
        delta["weight"] + delta["extra_net"] - delta["step_only"],
        results[fixed]["net"] - results[MAIN]["net"],
    )
    return dict(
        scenarios=len(results),
        starts=len(starts),
        gates=eligible,
        attribution=delta,
        example=example,
    )


if __name__ == "__main__":
    import sys

    src, bank, full, queue, out = map(Path, sys.argv[1:])
    result = review(src, bank, full, queue)
    with out.open("x") as f:
        json.dump(result, f, allow_nan=False, indent=1)
    print(result["attribution"], {k: v["passed"] for k, v in result["gates"].items()})
