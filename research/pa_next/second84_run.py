"""Independent five-slot accounts. Outcome classifications run only on completed trades."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from channel82_run import record
from compare import export
from early83_run import archives_for, compare
from floor72_run import MAIN, MINUTE, STANDARD
from second84_minute import load
from second84_signal import ARMS, check, choose, generate, simulate
from trend70_data import JOIN, LAST, START
from trend70_run import PERIODS
from value75_more import check as validate
from value75_panel import POOLS, panel
from verify_minute import require


def panels(parent, additional, pool):
    data, specs, ranks = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    plans = generate(data, specs, ranks, START, LAST)
    for w, (lo, hi) in PERIODS.items():
        yield w, data, data, specs, [p for p in plans if lo <= p.t < hi], lo, hi, MAIN
    for w, z, r, lo, hi in archives_for(parent, specs, pool):
        yield w, z, z, specs, generate(z, specs, r, lo, hi), lo, hi, STANDARD
    ps = [p for p in plans if p.t < JOIN]
    yield "common", data, data, specs, ps, START, JOIN, STANDARD
    minutes = load(parent, additional, data, [p for a in ARMS for p in choose(ps, a)])
    yield "common", data, minutes, specs, ps, START, JOIN, MINUTE


def trial(parent, additional, dest, pool):
    check()
    validate()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, raw, d, specs, all_plans, lo, hi, modes in panels(parent, additional, pool):
        selections = {arm: choose(all_plans, arm) for arm in ARMS}
        if "minute" not in modes:
            for p in all_plans:
                tabs["signals"].append(dict(pool=pool, window=w, **asdict(p)))
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            ref = {}
            for arm in ARMS:
                ps = selections[arm]
                k = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                b = simulate(ps, d, specs, rates, arm, lo, hi, kw)
                if "minute" in mode:
                    require(not b.reasons["gap"])
                    for row in b.trades:
                        if row["gaps"]:
                            require(
                                pool == "outside"
                                and arm == "first"
                                and row["s"] == "RDW"
                                and row["t"] == 1786035600
                                and row["gaps"] == 1
                            )
                            path = d["RDW"][0]
                            timestamps = path[:, 0]
                            i, j = timestamps.searchsorted([row["start"], row["end"]])
                            require(
                                set(range(row["start"], row["end"], 60))
                                - set(timestamps[i:j])
                                == {1786088040}
                            )
                for r in b.trades:
                    r["anchor"] = r["pole_time"]
                    r["regain"] = 0
                    r["adverse"] = 0
                    if r["attempt"]:
                        a = d[r["s"]][0]
                        i, j = a[:, 0].searchsorted([r["start"], r["end"]])
                        z = a[i:j]
                        z = z[z[:, 5] > 0]
                        side = r["side"]
                        visits = z[
                            side * (z[:, 2 if side == 1 else 3] - r["level"]) >= 0
                        ]
                        if len(visits):
                            r["regain"] = int(visits[0, 0])
                        r["adverse"] = int(r["regain"] > 0 and r["net"] < 0)
                record(tabs, k, b, d, lo, hi)
                z = [r for r in b.trades if r["attempt"]]
                tabs["accounts"][-1].update(
                    pull=len(z),
                    pull_net=sum(r["net"] for r in z),
                    regained=sum(bool(r["regain"]) for r in z),
                    adverse=sum(r["adverse"] for r in z),
                    expires=b.reasons["expiry"],
                    denied=b.reasons["budget"],
                    held=b.reasons["held"],
                    bad=b.reasons["invalid"],
                    chased=b.reasons["chase"],
                    rejected=b.reasons["priority"],
                    full=b.reasons["full"],
                )
                for name, prior in ref.items():
                    tabs["changes"].extend(
                        dict(**k, against=name, **v) for v in compare(prior, b.trades)
                    )
                if arm in ("guard", "clock"):
                    ref[arm] = b.trades
        print(pool, w, list(modes), flush=True)
    for name, z in tabs.items():
        export(dest / (name + ".csv"), z)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(parent, additional, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            tasks = [
                jobs.submit(trial, parent, additional, folder, pool)
                for pool, folder in zip(POOLS, dirs)
            ]
            for task in tasks:
                task.result()
        for name in sorted(p.name for p in dirs[0].glob("*.csv")):
            with (dest / name).open("xb") as f:
                for i, d in enumerate(dirs):
                    with (d / name).open("rb") as z:
                        if not i:
                            header = z.readline()
                            f.write(header)
                        else:
                            require(z.readline() == header)
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
