"""Independent five-slot accounts. Outcome classifications run only on completed trades."""

import json
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from channel82_run import record
from compare import export
from early83_run import compare
from peers86_run import panels
from peers86_signal import concentration
from swing87_engine import booked, check, split
from value75_more import check as validate
from value75_panel import POOLS
from verify_minute import require


def trial(parent, additional, dest, pool):
    check()
    validate()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, raw, d, specs, all_plans, lo, hi, modes in panels(parent, additional, pool):
        selections = split(all_plans)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            ref = {}
            for arm, b in booked(selections, d, specs, rates, lo, hi, kw):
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
                    shifted=sum(v["moves"] != "[]" for v in b.trades),
                    raises=sum(len(json.loads(v["moves"])) for v in b.trades),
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
