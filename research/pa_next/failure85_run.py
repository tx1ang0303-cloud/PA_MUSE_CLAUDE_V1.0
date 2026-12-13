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
from failure85_minute import load
from failure85_signal import ARMS, check, generate, simulate
from floor72_run import MAIN, MINUTE, STANDARD
from trend70_data import JOIN, LAST, START
from trend70_run import PERIODS
from value75_more import check as validate
from value75_panel import POOLS, panel
from verify_minute import require


def panels(parent, additional, pool):
    data, specs, ranks = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    plans = generate(data, specs, ranks, START, LAST)
    for w, (lo, hi) in PERIODS.items():
        yield w, data, data, specs, plans.between(lo, hi), lo, hi, MAIN
    for w, z, r, lo, hi in archives_for(parent, specs, pool):
        yield w, z, z, specs, generate(z, specs, r, lo, hi), lo, hi, STANDARD
    ps = plans.between(START, JOIN)
    yield "common", data, data, specs, ps, START, JOIN, STANDARD
    minutes = load(parent, additional, data, [p for a in ARMS for p in ps.choose(a)])
    yield "common", data, minutes, specs, ps, START, JOIN, MINUTE


def trial(parent, additional, dest, pool):
    check()
    validate()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, raw, d, specs, all_plans, lo, hi, modes in panels(parent, additional, pool):
        selections = {arm: all_plans.choose(arm) for arm in ARMS}
        if "minute" not in modes:
            for z in all_plans.events:
                tabs["events"].append(dict(pool=pool, window=w, **asdict(z)))
            for p in all_plans.parents + all_plans.inverse:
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
                b = simulate(
                    ps, all_plans.triggers(arm), d, specs, rates, arm, lo, hi, kw
                )
                if "minute" in mode:
                    require(
                        not b.reasons["gap"] and not any(r["gaps"] for r in b.trades)
                    )
                record(tabs, k, b, d, lo, hi)
                z = [r for r in b.trades if r["intervene"]]
                tabs["accounts"][-1].update(
                    watched=sum(bool(r["alert"]) for r in b.trades),
                    acted=len(z),
                    acted_net=sum(r["net"] for r in z),
                    expires=b.reasons["expiry"],
                    refused=b.reasons["budget"],
                    bad=b.reasons["invalid"],
                    held=b.reasons["held"],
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
