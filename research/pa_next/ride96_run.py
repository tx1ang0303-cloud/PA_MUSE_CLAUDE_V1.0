"""Independent account paths on frozen PA95 proposals. No exchange access."""

import json
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from boost92_data import load as annual
from boost92_review import audit, group
from compare import export
from edge93_audit import peak
from edge93_data import load as newer
from edge93_signal import Account
from floor72_run import MAIN, MINUTE
from lock94_audit import verify
from lock94_data import load as fresh
from pause95_audit import first_touch
from pause95_data import load as side
from pause95_review import compare
from pause95_signal import PAUSES
from pause95_stock import unpack
from ride96_trade import ARMS, Ride, check
from swing87_engine import policy
from swing87_more import strings
from swing87_verify import checked_decisions
from tranche90_audit import inspect
from tranche90_run import totals
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def trial(parent, folder, dest, pool):
    check()
    dest.mkdir()
    windows = group(folder / "seed", "windows")
    signals = group(folder / "seed", "signals")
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
    for key, info in windows.items():
        if key[0] != pool:
            continue
        _, w, m, book = key
        if pool == "paired":
            raw = sections[w]
        lo, hi = int(info[0]["lo"]), int(info[0]["hi"])
        plans = [unpack(z) for z in signals[key]]
        require(len(plans) == int(info[0]["n"]))
        if "minute" in m and minutes is None:
            whole = [
                unpack(z)
                for k in signals
                if k[0] == pool and "minute" in k[2]
                for z in signals[k]
            ]
            minutes = load(parent, folder / "minutes", raw, whole)
        d = minutes if "minute" in m else raw
        opts = dict((MAIN | MINUTE)[m])
        opts.pop("delay", None)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        active = book == "stock"
        for variant in ARMS:
            arm = ("stock_" if active else "") + variant
            h = {"pool": pool, "window": w, "mode": m, "arm": arm}

            def create(p, *args, sp=specs, use=active, kind=variant, src=raw):
                return Ride(
                    p,
                    *args,
                    style="late" if use and p.m == "stock" else "bank",
                    specs=sp,
                    variant=kind,
                    feed=src[p.s][0],
                )

            b = run(
                plans,
                d,
                specs,
                rates,
                policy("clock", plans, opts),
                lo,
                hi,
                trade_type=create,
                book_type=Account,
            )
            log = [strings(z) for z in b.log]
            checked_decisions(
                [strings(z) for z in b.decisions.values()],
                log,
                {(p.s, p.t): p for p in plans},
                opts,
                d,
                hi,
            )
            orders(log, len(b.trades))
            for z in b.trades:
                s = z["s"]
                r = {
                    **strings(z),
                    "mode": m,
                    "arm": "late" if active and z["m"] == "stock" else "bank",
                }
                if r["source"] in PAUSES:
                    first_touch(r, d[s][0])
                # PA94 knows only its original stop path. Audit through the
                # close that adds our floor. Later coverage is checked from
                # actual price/fee paths by ride96_audit, including PA94 headroom.
                prefix = r
                if (
                    z["trigger"]
                    and variant in ("guard", "late", "wave")
                    and r["arm"] == "late"
                ):
                    through = z["trigger"] + (60 if "minute" in m else 900)
                    if not z["be"] or z["be"] > through:
                        require(
                            all(ev[0] <= z["trigger"] for ev in json.loads(r["locks"]))
                        )
                        prefix = {**r, "be": str(through)}
                verify(prefix, d[s], float(specs[s]["tickSz"]))
                peak(r, *d[s])
                inspect({**r, "arm": "brake_bank"}, specs[s], raw[s][0], d[s], {})
                z["gain"] = z["change"] = 0.0
            row, mo = totals(b)
            if "minute" in m:
                require(not row["gaps"] and not b.reasons["gap"])
            for z in b.trades:
                del z["gain"], z["change"]
            del row["retained"], row["gained"]
            row["positive_loss"] = sum(
                z["peak"] > 1e-8 and z["net"] < -1e-8 for z in b.trades
            )
            out = [strings(z) for z in b.trades]

            if variant == "base":
                ctrl = row
                ref = out
                orig = [strings(v) for v in b.days]
            comp = h | compare(out, ref, [strings(v) for v in b.days], orig)
            row["triggers"] = sum(bool(z["trigger"]) for z in b.trades)
            row["moved"] = sum(len(json.loads(z["moves"])) for z in b.trades)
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


def main(parent, folder, dest):
    dest.mkdir()
    pools = (
        "joint",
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
        with ProcessPoolExecutor(max_workers=4) as jobs:
            tasks = [
                jobs.submit(trial, parent, folder, sub, pool)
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
