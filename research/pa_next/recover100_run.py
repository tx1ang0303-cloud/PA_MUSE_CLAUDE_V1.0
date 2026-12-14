"""Paired exits for the frozen PA99 signals."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from boost92_data import load as annual
from boost92_review import audit, group
from climax98_data import load as year24
from compare import export
from edge93_audit import peak
from edge93_data import load as newer
from floor72_run import MAIN, MINUTE
from lock94_data import load as fresh
from pause95_data import load as side
from pause95_review import compare
from pause95_stock import unpack
from quality97_data import load as blind
from recover100_cooldown import ALL, Cooldown, Extension, check
from swing87_engine import policy
from swing87_more import strings
from tranche90_audit import inspect
from tranche90_run import totals
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def trial(parent, folder, study, dest, job):
    pool = "joint" if job.startswith("minute") else job
    check()
    dest.mkdir()
    windows = group(study, "windows")
    signals = group(study, "signals")
    tabs = defaultdict(list)
    raw, specs, _ = panel(
        parent / "raw/baseline",
        parent / "raw/outside",
        pool if pool in ("original", "outside") else "joint",
    )
    minutes = None
    if pool == "paired":
        sections = {w: d for w, _, d, *_ in pairs(parent)}
    if pool == "transfer":
        raw = transfer(folder / "external")
    if pool == "annual":
        raw = annual(folder / "year22")
    if pool == "next":
        raw = newer(folder / "year23")
    if pool == "fresh":
        raw = fresh(folder / "year24")
    if pool == "side":
        raw = side(folder / "side22")
    if pool == "side23":
        raw = blind(folder / "side23")
    if pool == "side24":
        raw = year24(folder / "side24")
    for key, info in windows.items():
        if key[0] != pool:
            continue
        _, w, m, book = key
        if job != (m + "_" + book if "minute" in m else pool):
            continue
        if pool == "paired":
            raw = sections[w]
        lo, hi = int(info[0]["lo"]), int(info[0]["hi"])

        plans = [unpack(z) for z in signals[key]]
        if "minute" in m and minutes is None:
            minutes = load(parent, folder / "fine", raw, plans)
        d = minutes if "minute" in m else raw
        opts = dict((MAIN | MINUTE)[m])
        opts.pop("delay", 0)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for arm in ALL:
            h = {"pool": pool, "window": w, "mode": m, "arm": arm}
            b = run(
                plans,
                d,
                specs,
                rates,
                policy("clock", plans, opts),
                lo,
                hi,
                trade_type=partial(Extension, specs=specs, variant=arm),
                book_type=partial(Cooldown, variant=arm),
            )
            orders([strings(z) for z in b.log], len(b.trades))
            for z in b.trades:
                z["gain"] = z["change"] = 0.0
            row, mo = totals(b)
            del row["gained"], row["retained"]
            row["positive_loss"] = sum(
                z["net"] < -1e-8 and z["peak"] > 1e-8 for z in b.trades
            )
            if "minute" in m:
                require(not row["gaps"] and not b.reasons["gap"])
            for z in b.trades:
                del z["gain"], z["change"]
                s = z["s"]
                r = {**strings(z), "mode": m, "arm": "brake_bank"}
                peak(r, *d[s])
                inspect(r, specs[s], raw[s][0], d[s], {})
            out = [strings(z) for z in b.trades]
            if arm == "base":
                ctrl = row
                ref = out
                orig = [strings(v) for v in b.days]
            comp = h | compare(out, ref, [strings(v) for v in b.days], orig)
            row["proposed"] = sum(z["quotes"] != "[]" for z in b.trades)
            row["hit"] = sum(bool(z["action"]) for z in b.trades)
            row["ties"] = sum(z["ties"] for z in b.trades)
            tabs["decisions"].extend(h | v for v in b.decisions.values())
            close(
                row["net"] - float(ctrl["net"]),
                comp["common_delta"] + comp["new_net"] - comp["lost_net"],
            )
            delta = {
                f"change_{k}": row[k] - float(ctrl[k])
                for k in ("net", "back", "dd", "worst", "stock_net", "crypto_net")
            }
            values = [{"month": k, "net": str(v)} for k, v in mo.items()]
            stab, monthly = audit(
                (pool, w, m, arm),
                strings(row),
                out,
                [strings(z) for z in b.days],
                values,
            )
            tabs["stability"].append(stab)
            tabs["days"].extend(h | z for z in b.days)
            tabs["months"].extend(monthly)
            tabs["accounts"].append(h | row | delta)
            tabs["pairs"].append(comp)
            tabs["trades"].extend(h | z for z in b.trades)
            tabs["orders"].extend(
                h | {"base": "", "risk": "", "reserve": "", "nominal": ""} | z
                for z in b.log
            )

        print(pool, w, m, book, flush=True)
    for n, v in tabs.items():
        export(dest / (n + ".csv"), v)


def main(parent, folder, study, dest):
    dest.mkdir()
    pools = (
        "joint",
        "minute_bank",
        "side24",
        "minute_stress_bank",
        "side23",
        "original",
        "outside",
        "paired",
        "transfer",
        "annual",
        "next",
        "fresh",
        "side",
    )
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in pools]
        with ProcessPoolExecutor(max_workers=6) as jobs:
            tasks = [
                jobs.submit(trial, parent, folder, study, sub, pool)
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
