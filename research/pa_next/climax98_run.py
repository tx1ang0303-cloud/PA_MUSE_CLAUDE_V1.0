"""Joint and isolated accounts. Offers are sorted at their actual submission time."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from boost92_data import load as annual
from boost92_review import audit, group
from climax98_data import load as year24
from climax98_lag import choose
from climax98_signal import ARMS, KINDS, check, merge, scan
from compare import export, loadcsv
from edge93_audit import peak
from edge93_data import load as newer
from edge93_run import simulate
from edge93_signal import delayed
from floor72_run import MAIN, MINUTE
from lock94_data import load as fresh
from pause95_audit import first_touch
from pause95_data import load as side
from pause95_review import compare
from pause95_stock import unpack
from quality97_data import load as blind
from swing87_more import strings
from tranche90_audit import inspect
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel, rank
from verify_minute import require
from wave71_audit import close


def trial(parent, folder, study, dest, job, lag=None):
    pool = "joint" if job.startswith("minute") else job
    check()
    dest.mkdir()
    windows = group(study, "windows")
    signals = group(study, "signals")
    cache = {}
    tabs = defaultdict(list)
    raw, specs, _ = panel(
        parent / "raw/baseline",
        parent / "raw/outside",
        pool if pool in ("original", "outside") else "joint",
    )
    gates = defaultdict(lambda: defaultdict(dict))
    if lag:
        for r in loadcsv(lag / "history.csv"):
            if r["pool"] == pool:
                gates[r["window"]][int(r["t"])][r["source"]] = float(r["rank"])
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

        cache_key = w if pool == "paired" else pool
        if cache_key not in cache:
            bounds = [
                seq[0]
                for k, seq in windows.items()
                if k[0] == pool and (pool != "paired" or k[1] == w)
            ]
            lo0 = min(int(a["lo"]) for a in bounds)
            hi0 = max(int(a["hi"]) for a in bounds)
            cache[cache_key] = scan(raw, specs, rank(raw, specs), lo0, hi0)
        extra = [p for p in cache[cache_key] if lo <= p.t < hi]
        original = [unpack(z) for z in signals[pool, w, "base", book]]
        if "minute" in m and minutes is None:
            minutes = load(parent, folder / "fine", raw, original + extra)
        d = minutes if "minute" in m else raw
        opts = dict((MAIN | MINUTE)[m])
        wait = opts.pop("delay", 0)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for arm in ("base", "all", "best") if lag else ARMS:
            whole = (
                choose(original, extra, gates[w], arm)
                if lag
                else merge(original, extra, arm)
            )
            plans = (
                [q for p in whole if (q := delayed(p, raw[p.s][0], hi))]
                if wait
                else whole
            )
            if arm == "base":
                require(plans == [unpack(z) for z in signals[key]])
            h = {"pool": pool, "window": w, "mode": m, "arm": arm}
            b, row, mo = simulate(plans, d, specs, rates, lo, hi, opts)
            for z in b.trades:
                s = z["s"]
                r = {**strings(z), "mode": m, "arm": "brake_bank"}
                if r["source"] in KINDS:
                    first_touch(r, d[s][0])
                peak(r, *d[s])
                inspect(r, specs[s], raw[s][0], d[s], {})
            out = [strings(z) for z in b.trades]
            if arm == "base":
                ctrl = row
                ref = out
                orig = [strings(v) for v in b.days]
            comp = h | compare(out, ref, [strings(v) for v in b.days], orig)
            row["offered"] = len(whole)
            row["addon"] = sum(p.source in KINDS for p in plans)
            row["addon_fills"] = sum(z["source"] in KINDS for z in b.trades)
            row["addon_net"] = sum(z["net"] for z in b.trades if z["source"] in KINDS)
            tabs["signals"].extend(h | asdict(p) for p in plans)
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


def main(parent, folder, study, dest, lag=None):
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
                jobs.submit(trial, parent, folder, study, sub, pool, lag)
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
