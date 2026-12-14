"""Independent account for each arm. Event-level cash and order verification."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from cluster89_post import Context
from compare import export
from edge93_run import simulate
from edge93_signal import choose, delayed, draft
from floor72_run import MAIN
from lock94_run import sources as earlier
from pause95_data import load as transfer
from pause95_signal import ARMS, check, scan
from pause95_signal import select as merge
from swing87_more import strings
from tranche90_audit import inspect
from tranche90_run import select
from trend70_data import day
from triangle88_minute import load
from triangle88_signal import generate
from value75_panel import POOLS, panel, rank
from verify_minute import require


def sources(parent, snapshot, folder, pool):
    if pool != "side":
        yield from earlier(parent, snapshot, folder, pool)
        return
    d = transfer(folder / "side22")
    _, all_specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    specs = {s: all_specs[s] for s in d}
    lo, mid, hi = map(day, ["2022-01-01", "2022-07-01", "2023-01-01"])
    ideas = generate(d, specs, rank(d, specs), lo, hi)
    for w, x, y in (("year", lo, hi), ("first", lo, mid), ("second", mid, hi)):
        yield w, d, d, specs, [p for p in ideas if x <= p.t < y], x, y, MAIN


def trial(parent, snapshot, folder, dest, pool):
    check()
    dest.mkdir()
    ctx = Context()
    tabs = defaultdict(list)
    for w, raw, d, specs, ideas, lo, hi, modes in sources(
        parent, snapshot, folder, pool
    ):
        original = select(ctx, w, ideas, lo, hi)["tandem"]
        extra = scan(raw, specs, rank(raw, specs), lo, hi)
        if "minute" in modes:
            d = load(parent, snapshot, raw, original + extra)
        orig = [draft(p, raw[p.s][0]) for p in original]
        addon = [draft(p, raw[p.s][0]) for p in extra]
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for arm in ARMS:
            ps = merge(orig, addon, arm)
            entries = choose(ps, raw, specs, hi, "bank")
            require(len(ps) == len(entries))
            for m, kw in modes.items():
                opts = dict(kw)
                plans = (
                    [q for p in entries if (q := delayed(p, raw[p.s][0], hi))]
                    if opts.pop("delay", 0)
                    else entries
                )
                b, row, mo = simulate(plans, d, specs, rates, lo, hi, opts)
                if "minute" in m:
                    require(not row["gaps"] and not b.reasons["gap"])
                h = {"pool": pool, "window": w, "mode": m, "arm": arm}
                count = 0
                for z in b.trades:
                    s = z["s"]
                    count += inspect(
                        dict(strings(z), mode=m, arm="brake_bank"),
                        specs[s],
                        raw[s][0],
                        d[s],
                        {},
                    )
                tabs["signals"].extend({**h, **asdict(p)} for p in plans)
                tabs["accounts"].append(
                    dict(
                        **h,
                        **row,
                        checks=count,
                        original=len(original),
                        eligible=len(entries),
                        sent=len(plans),
                    )
                )
                tabs["trades"].extend({**h, **z} for z in b.trades)
                tabs["months"].extend(dict(**h, month=k, net=v) for k, v in mo.items())
                tabs["days"].extend({**h, **v} for v in b.days)
                tabs["orders"].extend(
                    {**h, "base": "", "risk": "", "reserve": "", "nominal": "", **z}
                    for z in b.log
                )
        print(pool, w, flush=True)
    for name, seq in tabs.items():
        export(dest / (name + ".csv"), seq)


def main(parent, snapshot, folder, dest):
    dest.mkdir()
    pools = (*POOLS, "paired", "transfer", "annual", "next", "fresh", "side")
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in pools]
        with ProcessPoolExecutor(max_workers=5) as jobs:
            tasks = [
                jobs.submit(trial, parent, snapshot, folder, sub, pool)
                for pool, sub in zip(pools, dirs)
            ]
            for job in tasks:
                job.result()
        for path in sorted(dirs[0].glob("*.csv")):
            with (dest / path.name).open("xb") as f:
                for i, sub in enumerate(dirs):
                    with (sub / path.name).open("rb") as z:
                        if not i:
                            header = z.readline()
                            f.write(header)
                        else:
                            require(header == z.readline())
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
