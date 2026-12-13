"""Independent account paths with attribution to ideas excluded at the original time."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from channel82_signal import ARMS, check, tag
from channel82_wait import ARMS as WATCH
from channel82_wait import Position, Waiting, confirm
from compare import export
from follow73_run import metrics
from regime79_panel import panels
from retain76_trade import Policy, Retain
from swing74_run import details
from value75_more import check as check_source
from value75_more import keep
from value75_panel import POOLS
from value75_run import changes
from verify_minute import require
from wave71_book import run


def record(tabs, k, b, data, lo, hi):
    totals, month = metrics(b)
    z = b.trades
    profit = totals["net"] - sum(
        sorted([max(0, r["net"]) for r in z], reverse=True)[:3]
    )
    tabs["accounts"].append(
        {
            **k,
            "names": len(data),
            **totals,
            **details(b, lo, hi),
            "gap_pending": b.reasons["gap"],
            "ex3": profit,
            "losses": sum(r["net"] < 0 for r in z),
            "before": sum(r["net"] for r in z if not r["be"]),
            "after": sum(r["net"] for r in z if r["be"]),
        }
    )
    tabs["trades"].extend({**k, **v} for v in z)
    tabs["orders"].extend(
        {**k, "base": "", "nominal": "", "risk": "", "reserve": "", **v} for v in b.log
    )
    tabs["months"].extend(dict(**k, month=m, net=v) for m, v in month.items())
    if k["window"] in ("full", "recent"):
        tabs["days"].extend({**k, **day} for day in b.days)


def simulate(root, additional, fresh, dest, sample, wait=False):
    if wait:
        confirm()
    check()
    check_source()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, ps, original, data, specs, lo, hi, modes in panels(
        root, additional, fresh, sample
    ):
        valid = [p for p in ps if lo <= p.t < hi]
        signals = tag(valid, original)
        rates = {s: dict(f) for s, (_, f) in data.items()}
        if not wait and "minute" not in modes:
            tabs["signals"].extend(
                dict(
                    pool=sample,
                    window=w,
                    s=p.s,
                    t=p.t,
                    side=p.side,
                    market=p.m,
                    pushes=p.pushes,
                    **asdict(signals[p.s, p.t]),
                )
                for p in valid
            )
        flags = frozenset(k for k, c in signals.items() if not c.admit("protect"))
        for entry in ("drive",) if wait else ("drive", "ref"):
            plans = [p for p in valid if keep(p, entry)]
            for mode, kw in modes.items():
                for arm in WATCH if wait else ARMS:
                    k = {
                        "pool": sample,
                        "entry_rule": entry,
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    chosen = (
                        plans
                        if wait
                        else [p for p in plans if signals[p.s, p.t].admit(arm)]
                    )
                    b = run(
                        chosen,
                        data,
                        specs,
                        rates,
                        Waiting(route=arm, flags=flags, **kw)
                        if wait
                        else Policy(policy="guard", **kw),
                        lo,
                        hi,
                        trade_type=Position if wait else Retain,
                    )
                    record(tabs, k, b, data, lo, hi)
                    if "minute" in mode:
                        require(
                            not b.reasons["gap"]
                            and not any(r["gaps"] for r in b.trades)
                        )
                    if arm == "guard":
                        control = b.trades
                        continue
                    pairs, info = changes(
                        control, b.trades, {(p.s, p.t, p.side) for p in chosen}
                    )
                    if not wait:
                        require(info["same_fill"] == info["common"])
                    tabs["impact"].append(dict(**k, **info))
                    tabs["changes"].extend({**k, **v} for v in pairs)
        print(sample, w, list(modes), flush=True)
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(root, additional, fresh, dest, wait=False):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            check_tasks = [
                jobs.submit(simulate, root, additional, fresh, folder, s, wait)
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
    main(*map(Path, sys.argv[1:5]), wait=sys.argv[5:] == ["--wait"])
