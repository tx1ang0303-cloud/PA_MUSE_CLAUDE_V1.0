"""Post-selection validation with a frozen rule, delayed admission and a finer clock."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from trend70_data import JOIN, START, day, load
from trend70_run import PERIODS
from verify_minute import require
from wave71_book import run
from wave71_history import WINDOWS, archive, verify
from wave71_rank import DAY, screen
from wave71_run import stats
from wave71_trade import Rule


def blocks(study):
    family = defaultdict(list)
    for z in loadcsv(study / "months.csv"):
        if z["period"] == "full" and z["month"] < "2026-12":
            family[z["kind"], z["case"]].append(float(z["net"]))
    arr = np.array(list(family.values())).T
    require(arr.shape == (22, 18))
    idx = list(family).index(("B", "short"))
    rng = np.random.default_rng(7101)
    sel = (rng.integers(0, len(arr), size=(20000, 8, 1)) + np.arange(3)) % len(arr)
    samples = arr[sel.reshape(len(sel), -1)[:, : len(arr)]].sum(1)
    totals = arr.sum(0)
    null = (samples - totals).max(1)
    adjusted = (1 + (null >= totals[idx]).sum()) / (len(null) + 1)
    low, med, high = np.quantile(samples[:, idx], [0.025, 0.5, 0.975])
    return {
        "total": totals[idx],
        "low": low,
        "median": med,
        "high": high,
        "positive": (samples[:, idx] > 0).mean(),
        "adjusted": adjusted,
    }


def main(folder, history, study, out):
    verify(history)
    data, specs, ranks = load(folder)
    plans = [p for p in screen(data, specs, ranks) if p.kind == "B"]
    out.mkdir()
    results = defaultdict(list)
    results["resample"].append(blocks(study))

    def batch(universe, ps, name, lo, hi, modes):
        rates = {s: dict(f) for s, (_, f) in universe.items()}
        for case, options in modes.items():
            rule = Rule(timeout=DAY, **options)
            b = run(ps, universe, specs, rates, rule, lo, hi)
            stats_row, months = stats(b)
            key = {"window": name, "mode": case}
            results["summary"].append({**key, "names": len(universe), **stats_row})
            results["trades"].extend({**key, **h} for h in b.trades)
            results["months"].extend(
                dict(**key, month=x, net=v) for x, v in months.items()
            )
            results["days"].extend({**key, **z} for z in b.days)
            results["orders"].extend(
                {**key, "base": "", "nominal": "", "risk": "", "reserve": "", **z}
                for z in b.log
            )
            if "minute" in case:
                require(not stats_row["gaps"] and not b.reasons["gap"])
        print(name, flush=True)

    standard = {"base": {}, "stress": {"fee": 19, "slip": 5}}
    for label, (lo, hi) in PERIODS.items():
        batch(data, plans, label, lo, hi, dict(**standard, delay={"delay": 900}))
    for label, (start, end, _, _) in WINDOWS.items():
        old, ranks = archive(history, label, specs)
        lo, hi = day(start), day(end)
        other = [p for p in screen(old, specs, ranks, lo, hi) if p.kind == "B"]
        batch(old, other, label, lo, hi, standard)
    with np.load(history / "minutes.npz") as z:
        detailed = {s: (z[s], data[s][1]) for s in z.files}
    batch(data, plans, "common", START, JOIN, standard)
    batch(
        detailed,
        plans,
        "common",
        START,
        JOIN,
        {"minute": {"bar": 60}, "minute_stress": {"bar": 60, "fee": 19, "slip": 5}},
    )
    for name, rows in results.items():
        export(out / (name + ".csv"), rows)
    print("trades", len(results["trades"]))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
