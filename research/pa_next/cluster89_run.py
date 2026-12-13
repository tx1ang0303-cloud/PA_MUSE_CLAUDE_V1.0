"""Independent five-slot accounts. Outcome classifications run only on completed trades."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cluster89_engine as api
import cluster89_post as post
from channel82_run import record
from compare import export
from early83_run import compare
from failure85_verify import verify_account
from peers86_signal import concentration
from peers86_verify import cash
from swing87_earlier import check as validate_previous
from swing87_more import strings
from trend70_data import date
from triangle88_run import panels
from value75_more import check as validate
from value75_panel import POOLS
from verify_minute import require


def trial(parent, additional, dest, pool, later):
    post.check()
    context = post.Context()
    arms = post.ARMS if later else api.ARMS
    validate()
    validate_previous()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, raw, d, specs, all_plans, lo, hi, modes in panels(parent, additional, pool):
        links = api.Links(raw)
        selections = (
            context.select(w, all_plans, links, lo, hi)
            if later
            else api.selects(all_plans)
        )
        if "minute" not in modes:
            for p in all_plans:
                tabs["signals"].append(dict(pool=pool, window=w, **asdict(p)))
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            ref = {}
            for arm in arms:
                ps = selections[arm]
                b = api.simulate(
                    ps,
                    d,
                    specs,
                    rates,
                    lo,
                    hi,
                    kw,
                    post.route(arm) if later else arm,
                    links,
                )
                k = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                tabs["decisions"].extend(dict(**k, **v) for v in b.decisions)
                if "minute" in mode:
                    require(
                        not b.reasons["gap"] and not any(r["gaps"] for r in b.trades)
                    )
                record(tabs, k, b, d, lo, hi)
                tabs["accounts"][-1].update(
                    **concentration(b.trades),
                    **api.summary(b),
                    startdate=date(lo),
                    lastdate=date(hi - 1),
                    expires=b.reasons["expiry"],
                    refused=b.reasons["budget"],
                    bad=b.reasons["invalid"],
                    held=b.reasons["held"],
                )
                plans = {(p.s, p.t): p for p in ps}
                require(len(plans) == len(ps))
                log = [strings(r) for r in b.log]
                trades = [strings(dict(r, arm=arm)) for r in b.trades]
                h = strings(tabs["accounts"][-1])
                verify_account(h, trades, log, plans, specs, d, mode, kw, hi, {})
                cash(h, trades)
                for name, prior in ref.items():
                    if arm in api.CONTROL or name not in (
                        "guard",
                        "clock",
                        api.source(arm),
                    ):
                        continue
                    tabs["changes"].extend(
                        dict(**k, against=name, **v) for v in compare(prior, b.trades)
                    )
                if arm in api.CONTROL:
                    ref[arm] = b.trades
        print(pool, w, list(modes), flush=True)
    for name, z in tabs.items():
        export(dest / (name + ".csv"), z)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(parent, additional, dest, later=False):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        pools = (*POOLS, "paired")
        dirs = [Path(tmp) / s for s in pools]
        with ProcessPoolExecutor(max_workers=4) as jobs:
            tasks = [
                jobs.submit(trial, parent, additional, folder, pool, later)
                for pool, folder in zip(pools, dirs)
            ]
            for task in tasks:
                task.result()
        for name in sorted(p.name for p in dirs[0].glob("*.csv")):
            with (dest / name).open("xb") as f:
                for i, d in enumerate(dirs):
                    if d.name == "paired" and name == "days.csv":
                        require(not (d / name).exists())
                        continue
                    with (d / name).open("rb") as z:
                        if not i:
                            header = z.readline()
                            f.write(header)
                        else:
                            require(z.readline() == header)
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    require(len(sys.argv) == 4 or (len(sys.argv) == 5 and sys.argv[4] == "extra"))
    main(*map(Path, sys.argv[1:4]), later=len(sys.argv) == 5)
