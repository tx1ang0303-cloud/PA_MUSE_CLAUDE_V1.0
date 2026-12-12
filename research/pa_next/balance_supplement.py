"""Exploratory test after the main experiment. Does stricter replacement add value?"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from account import run
from balance_queue import decompose
from balance_study import StudyTape, member
from balance_verify import compare_swaps
from compare import export, loadcsv
from paper_delay import PaperDelay
from payoff_study import prepare
from queue_probe import arrivals
from verify_minute import audit, require

SAMPLES = ["2025", "2026", "expanded", "combined", "all"]


def check(label, out, tape, plans, events, grades, eligible, record):
    totals = 0
    for row in loadcsv(out / (label + "_receipts.csv")):
        lo, hi = grades[row["old"]], grades[row["new"]]
        require(lo["aligned_avg"] and hi["aligned_avg"] and lo["asof"] == hi["asof"])
        before = int(lo["aligned"]) * float(row["old_risk"])
        require(int(hi["aligned"]) * float(row["request_risk"]) > before)
        if row["outcome"] == "confirmed":
            require(int(hi["aligned"]) * float(row["risk"]) > before)
        totals += 1
    require(compare_swaps(out, label, record, plans, tape, eligible, events) == totals)


def evaluate(task):
    src, main, out, case = task
    baseline = case + "_base"
    label = case + "_dual"
    grades = {r["key"]: r for r in loadcsv(main / "grades.csv")}
    plans = {
        r["key"]: r
        for r in loadcsv(src / "universe.csv")
        if member(r, case) and int(grades[r["key"]]["base"])
    }
    seq, caps, guards = prepare(list(plans.values()), "halves")
    edges = {
        p: (int(grades[p.key]["asof"]), int(grades[p.key]["aligned"]))
        for p in seq
        if grades[p.key]["aligned_avg"]
    }
    paths = json.loads((main / "events.json").read_text())
    samples = []
    receipts = []
    previous = loadcsv(main / (baseline + "_arrivals.csv"))
    year = "2025" if case == "2025" else "2026"
    with StudyTape(src) as tape:
        delay = PaperDelay(seq, lambda s: tape.prices(year, s)[0])
        for seed, r in enumerate(previous):
            require(seed == int(r["seed"]))
            delay.log.clear()
            t, d, c, n = run(
                arrivals(seq, seed),
                tape.meta,
                lambda p: paths.get(p.key),
                "bounded",
                caps=caps,
                input_order=True,
                side_limits=guards,
                delay=delay,
                edges=edges,
            )
            require(
                n["peak_slots"] <= 5 and n["swaps"] == n.get("confirmed", 0) == len(c)
            )
            require(
                n.get("requests", 0)
                == len(delay.log)
                == sum(n.get(k, 0) for k in ("confirmed", "uncertain", "missed"))
            )
            s = dict(seed=seed)
            for tag in [
                "requests",
                "confirmed",
                "missed",
                "uncertain",
                "late_ineligible",
            ]:
                s[tag] = n.get(tag, 0)
            for k in ["net", "stress"]:
                s["fifo_" + k] = float(r["fifo_" + k])
                s["delayed_" + k] = math.fsum(x[k] for x in t)
                s["delayed_delta_" + k] = s["delayed_" + k] - s["fifo_" + k]
                s["vs_original_" + k] = s["delayed_" + k] - float(r["delayed_" + k])
            samples.append(s)
            receipts.extend(dict(seed=seed, **x) for x in delay.log)
            if seed == 0:
                for suffix, entries in [("", t), ("_decisions", d), ("_changes", c)]:
                    export(out / (label + suffix + ".csv"), entries)
                audit(
                    out,
                    label,
                    dict(account=n, sections=dict(total=dict(net=s["delayed_net"]))),
                    tape.meta,
                )
        require(len(samples) == 64)
        export(out / (label + "_arrivals.csv"), samples)
        export(out / (label + "_receipts.csv"), receipts)
        attr = decompose(out, label, seq, paths)
        info = dict(
            arrivals=dict(
                requests=len(receipts),
                delay_net=attr["median_total_net"],
                **{
                    tag: sum(s[tag] for s in samples)
                    for tag in ("confirmed", "uncertain", "missed")
                },
            ),
            attribution=attr,
        )
        for k in ["net", "stress"]:
            vals = [s["vs_original_" + k] for s in samples]
            info[k] = dict(
                mean=math.fsum(vals) / 64,
                positive=sum(n > 1e-9 for n in vals),
                negative=sum(n < -1e-9 for n in vals),
            )
        check(label, out, tape, plans, paths, grades, set(plans), info)
        print(
            case,
            len(receipts),
            info["arrivals"]["confirmed"],
            attr["unique"],
            round(attr["confirmed_net"], 4),
            round(info["net"]["mean"], 4),
            flush=True,
        )
        return info


def study(src, main, out, jobs):
    out.mkdir()
    with ProcessPoolExecutor(jobs) as pool:
        results = dict(
            zip(
                SAMPLES,
                pool.map(evaluate, [(src, main, out, g) for g in SAMPLES]),
                strict=True,
            )
        )
    (out / "summary.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name in ["src", "main", "out"]:
        cli.add_argument(name, type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    a = cli.parse_args()
    study(a.src, a.main, a.out, a.jobs)
