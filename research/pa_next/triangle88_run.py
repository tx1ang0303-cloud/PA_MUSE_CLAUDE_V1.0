"""Independent five-slot accounts. Outcome classifications run only on completed trades."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import triangle88_extra as extra
import triangle88_signal as base
from channel82_run import record
from compare import export
from early83_run import archives_for, compare
from failure85_verify import verify_account
from floor72_run import MAIN, MINUTE, STANDARD
from peers86_signal import concentration
from peers86_verify import cash
from swing87_earlier import check as validate_previous
from swing87_more import strings
from swing87_verify import checked_decisions
from trend70_data import JOIN, LAST, START, date
from trend70_run import PERIODS
from triangle88_minute import load
from triangle88_signal import generate
from value75_more import check as validate
from value75_panel import POOLS, panel, rank
from verify_minute import require
from wave71_rank import DAY


def pairs(parent):
    _, x, _ = panel(parent / "raw/baseline", parent / "raw/outside", "original")
    _, y, _ = panel(parent / "raw/baseline", parent / "raw/outside", "outside")
    specs = x | y
    seq = {w: (a, lo, hi) for w, a, _, lo, hi in archives_for(parent, x, "original")}
    times = set()
    for w, z, _, lo, hi in archives_for(parent, y, "outside"):
        a, j, k = seq[w]
        require(
            lo == j
            and hi == k
            and not (a.keys() & z.keys())
            and times.isdisjoint(range(lo, hi, DAY))
        )
        times.update(range(lo, hi, DAY))
        d = a | z
        yield (
            w,
            d,
            d,
            specs,
            generate(d, specs, rank(d, specs), lo, hi),
            lo,
            hi,
            STANDARD,
        )
    require(len(times) == 486)


def panels(parent, additional, pool):
    if pool == "paired":
        yield from pairs(parent)
        return
    data, specs, ranks = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    plans = generate(data, specs, ranks, START, LAST)
    for w, (lo, hi) in PERIODS.items():
        yield w, data, data, specs, [p for p in plans if lo <= p.t < hi], lo, hi, MAIN
    for w, z, r, lo, hi in archives_for(parent, specs, pool):
        yield w, z, z, specs, generate(z, specs, r, lo, hi), lo, hi, STANDARD
    ps = [p for p in plans if p.t < JOIN]
    yield "common", data, data, specs, ps, START, JOIN, STANDARD
    minutes = load(parent, additional, data, ps)
    yield "common", data, minutes, specs, ps, START, JOIN, MINUTE


def trial(parent, additional, dest, pool, later):
    api = extra if later else base
    api.check()
    validate()
    validate_previous()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, raw, d, specs, all_plans, lo, hi, modes in panels(parent, additional, pool):
        selections = api.split(all_plans)
        if "minute" not in modes:
            for p in all_plans:
                tabs["signals"].append(dict(pool=pool, window=w, **asdict(p)))
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            ref = {}
            for arm, b in api.booked(selections, d, specs, rates, lo, hi, kw):
                ps = selections[arm]
                k = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                tabs["decisions"].extend(dict(**k, **v) for v in b.decisions.values())
                if "minute" in mode:
                    require(
                        not b.reasons["gap"] and not any(r["gaps"] for r in b.trades)
                    )
                record(tabs, k, b, d, lo, hi)
                tabs["accounts"][-1].update(
                    **concentration(b.trades),
                    startdate=date(lo),
                    lastdate=date(hi - 1),
                    expires=b.reasons["expiry"],
                    refused=b.reasons["budget"],
                    bad=b.reasons["invalid"],
                    held=b.reasons["held"],
                )
                plans = {(p.s, p.t): p for p in ps}
                require(len(plans) == len(ps))
                decisions = [strings(r) for r in b.decisions.values()]
                log = [strings(r) for r in b.log]
                checked_decisions(decisions, log, plans, kw, d, hi)
                trades = [strings(dict(r, arm=arm)) for r in b.trades]
                h = strings(tabs["accounts"][-1])
                verify_account(h, trades, log, plans, specs, d, mode, kw, hi, {})
                cash(h, trades)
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
