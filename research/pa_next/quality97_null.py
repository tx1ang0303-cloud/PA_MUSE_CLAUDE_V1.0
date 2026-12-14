"""Post-hoc account benchmark, conditional on observed monthly veto counts.
Uses future counts within a month and cannot be used as a live strategy.
"""

import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from boost92_review import group
from compare import export
from edge93_signal import Account
from lock94_trade import Lock
from pause95_stock import unpack
from quality97_data import load
from quality97_model import check
from swing87_engine import policy
from trend70_data import date
from value75_panel import panel
from verify_minute import require
from wave71_book import run

N = 200
CASES = (("joint", "full"), ("joint", "recent"), ("side23", "year"))


def draw(groups, seed):
    rng = random.Random(seed)
    return {
        i for bag, targets in groups.values() for i in rng.sample(bag, len(targets))
    }


def batch(parent, folder, study, job):
    i, offset = job
    p, w = CASES[i]
    data, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    if p == "side23":
        data = load(folder / "side23")
    k = p, w, "base", "bank"
    row = group(study, "windows")[k][0]
    lo, hi = int(row["lo"]), int(row["hi"])
    seq = [unpack(z) for z in group(study, "signals")[k]]
    forecasts = group(study, "forecasts")[k]
    baskets = defaultdict(lambda: ([], []))
    for j, (plan, f) in enumerate(zip(seq, forecasts, strict=True)):
        if int(f["n"]) > 0:
            bag, targets = baskets[date(plan.initial)[:7], plan.m]
            bag.append(j)
            if float(f["value"]) <= 0:
                targets.append(j)
    removed = {i for _, targets in baskets.values() for i in targets}
    rates = {s: dict(f) for s, (_, f) in data.items()}
    results = []
    for trial in range(offset, N, 4):
        seed = 970000 + i * 1000 + trial
        omit = draw(baskets, seed)
        require(len(omit) == len(removed))
        plans = [p for j, p in enumerate(seq) if j not in omit]
        b = run(
            plans,
            data,
            specs,
            rates,
            policy("clock", plans, {}),
            lo,
            hi,
            trade_type=partial(Lock, style="bank", specs=specs),
            book_type=Account,
        )
        require(b.maxslots <= 5)
        results.append(
            {
                "pool": p,
                "window": w,
                "trial": trial,
                "seed": seed,
                "omitted": len(omit),
                "different": len(omit - removed),
                "fills": len(b.trades),
                "net": b.settled - 500,
                "dd": b.dd,
                "back": sum(z["back"] for z in b.trades),
                "flip": sum(z["net"] < -1e-8 and z["peak"] > 1e-8 for z in b.trades),
            }
        )
    return results


def main(parent, folder, study, books, dest):
    check()
    dest.mkdir()
    accounts = group(books, "accounts")
    results = []
    report = []
    tasks = [(i, j) for i in range(len(CASES)) for j in range(4)]
    with ProcessPoolExecutor(max_workers=6) as jobs:
        for rows in jobs.map(partial(batch, parent, folder, study), tasks):
            results.extend(rows)
    for p, w in CASES:
        model = accounts[(p, w, "base", "value")][0]
        sub = [z for z in results if (z["pool"], z["window"]) == (p, w)]
        require(len({z["seed"] for z in sub}) == len(sub) == N)
        require(all(z["omitted"] == int(model["withheld"]) for z in sub))
        for metric in ("net", "back", "dd", "positive_loss"):
            x = float(model[metric])
            vals = np.array(
                [z["flip" if metric == "positive_loss" else metric] for z in sub]
            )
            wins = np.sum((x - vals) * (1 if metric == "net" else -1) > 1e-8)
            ties = np.sum(abs(vals - x) <= 1e-8)
            a, b, c = np.quantile(vals, [0.05, 0.5, 0.95])
            report.append(
                {
                    "pool": p,
                    "window": w,
                    "metric": metric,
                    "model": x,
                    "p05": a,
                    "median": b,
                    "p95": c,
                    "wins": wins,
                    "ties": ties,
                    "n": N,
                }
            )
    export(dest / "runs.csv", results)
    export(dest / "comparison.csv", report)
    print("randomized", len(results))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
