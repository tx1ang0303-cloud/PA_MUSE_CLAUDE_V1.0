"""Separate ordered-account experiment with no opportunistic refilling."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export
from entry78_reserve import check, mirror
from entry78_run import panels, record
from entry78_signal import ARMS, prepare
from floor72_run import STANDARD
from follow73_run import metrics
from swing74_run import attribution, delta
from trend70_data import RECENT, START, date
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_rank import DAY


def restart(cases, original, specs, rates, tabs, pool):
    seq = {arm: defaultdict(list) for arm in ARMS}
    for arm, ideas in cases.items():
        for p in ideas:
            seq[arm][p.drive].append(p)
    for i, lo in enumerate(range(START, RECENT + 1, DAY)):
        hi = lo + 91 * DAY
        day_plans = {k: [p for t in range(lo, hi, DAY) for p in seq[k][t]] for k in seq}
        for mode, opts in STANDARD.items():
            books = mirror(day_plans, original, original, specs, rates, opts, lo, hi)
            for arm, b in books.items():
                tabs["rolling"].append(
                    dict(
                        pool=pool,
                        start=date(lo),
                        last=date(hi - 1),
                        mode=mode,
                        arm=arm,
                        **metrics(b)[0],
                    )
                )
        if i % 150 == 0:
            print(pool, i, flush=True)


def simulate(root, additional, dest, sample):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, ps, original, data, specs, lo, hi, modes in panels(root, additional, sample):
        raw = [p for p in ps if lo <= p.t < hi and keep(p, "drive")]
        cases, _ = prepare(raw, original)
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for mode, opts in modes.items():
            books = mirror(cases, original, data, specs, rates, opts, lo, hi)
            for arm, b in books.items():
                key = {
                    "pool": sample,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                record(tabs, key, b, data, lo, hi, len(raw))
                tabs["accounts"][-1].update(
                    denied=b.reasons["budget"] + b.reasons["paused"]
                )
                if arm == "guard":
                    continue
                pairs = list(delta(books["guard"].trades, b.trades))
                y = attribution(pairs)
                require(
                    y["added"] == 0
                    and y["worse"] == 0
                    and y["same_fill"] == y["common"]
                )
                omitted = [r["old"] for r in pairs if r["group"] == "omitted"]
                tabs["impact"].append(
                    dict(
                        **key,
                        **y,
                        avoided=sum(-x for x in omitted if x < 0),
                        forgone=sum(x for x in omitted if x > 0),
                    )
                )
                tabs["pairs"].extend({**key, **v} for v in pairs)
        print(sample, w, list(modes), flush=True)
        if w == "full":
            restart(cases, original, specs, rates, tabs, sample)
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(root, additional, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            check_tasks = [
                jobs.submit(simulate, root, additional, folder, s)
                for s, folder in zip(POOLS, dirs)
            ]
            for future in check_tasks:
                future.result()
        for name in sorted(p.name for p in dirs[0].glob("*.csv")):
            with (dest / name).open("xb") as out:
                for j, folder in enumerate(dirs):
                    with (folder / name).open("rb") as f:
                        if j == 0:
                            header = f.readline()
                            out.write(header)
                        else:
                            require(f.readline() == header)
                        shutil.copyfileobj(f, out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
