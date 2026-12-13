"""Build complete entry histories once, then apply only timestamped decisions."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export
from entry78_reserve import mirror
from entry78_run import effect, record
from entry78_signal import Entry, Position, resolve
from regime79_panel import panels
from regime79_signal import ARMS, check, prepare
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_book import run


def simulate(root, additional, fresh, dest, sample):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, ps, original, data, specs, lo, hi, modes in panels(
        root, additional, fresh, sample
    ):
        raw = [p for p in ps if lo <= p.t < hi]
        cases, info = prepare(raw, original)
        if "minute" not in modes:
            tabs["signals"].extend(dict(pool=sample, window=w, **x) for x in info)
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for entry in ("drive", "ref"):
            sets = {k: [p for p in v if keep(p, entry)] for k, v in cases.items()}
            for mode, opts in modes.items():
                rule = Entry(**opts)
                reserved = (
                    mirror(
                        sets,
                        original,
                        data,
                        specs,
                        rates,
                        opts,
                        lo,
                        hi,
                        policies=dict.fromkeys(ARMS, "guard"),
                    )
                    if entry == "drive"
                    else {}
                )
                for route in ("free", "reserved") if reserved else ("free",):
                    for arm in ARMS:
                        key = {
                            "pool": sample,
                            "route": route,
                            "entry_rule": entry,
                            "window": w,
                            "mode": mode,
                            "arm": arm,
                        }
                        plans = resolve(sets[arm], original, arm, rule.delay, hi)
                        if route == "reserved" or (arm == "guard" and reserved):
                            b = reserved[arm]
                        else:
                            b = run(
                                plans,
                                data,
                                specs,
                                rates,
                                rule,
                                lo,
                                hi,
                                trade_type=Position,
                            )
                        record(tabs, key, b, data, lo, hi, len(sets["guard"]))
                        tabs["accounts"][-1].update(
                            denied=b.reasons["budget"] + b.reasons["paused"]
                        )
                        if arm == "guard":
                            before = b.trades
                            continue
                        pairs, result = effect(
                            before, b.trades, plans, original, arm, rule.delay
                        )
                        tabs["pairs"].extend({**key, **v} for v in pairs)
                        tabs["impact"].append({**key, **result})
        print(sample, w, list(modes), flush=True)
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(root, additional, fresh, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            check_tasks = [
                jobs.submit(simulate, root, additional, fresh, folder, s)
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
