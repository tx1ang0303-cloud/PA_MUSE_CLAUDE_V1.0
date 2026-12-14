"""New measuring gap entries and original candidates under the shared account."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from boost92_data import load as annual
from boost92_review import audit, group
from channel101_data import load as blind21
from channel101_minute import load
from climax98_data import load as year24
from compare import export
from edge93_audit import peak
from edge93_data import load as newer
from edge93_signal import Trade, delayed
from floor72_run import MAIN, MINUTE
from lock94_data import load as fresh
from pause95_data import load as side
from pause95_review import compare
from pause95_stock import unpack
from quality97_data import load as blind
from slots99_audit import audit as review_slots
from slots99_book import Slots
from slots99_isolate import isolate
from space103_data import load as held
from space103_signal import ARMS, NEW, check, scan, score_old, select
from swing87_engine import policy
from swing87_more import strings
from sync102_data import load as third
from sync102_run import confirm_fill
from tranche90_audit import inspect
from tranche90_run import totals
from trend91_data import load as transfer
from triangle88_run import pairs
from value75_panel import panel, rank
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def trial(parent, folder, study, dest, job):
    pool = "joint" if job.startswith("minute") else job
    check()
    stored = {}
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
    if pool == "side21":
        raw = blind21(folder / "side21")
    if pool == "side24":
        raw = year24(folder / "side24")
    if pool == "third23":
        raw = third(folder / "third23")
    if pool in ("prior20", "third24"):
        raw = held(folder / pool)
    for key, info in windows.items():
        if key[0] != pool:
            continue
        _, w, m, book = key
        if job != (m + "_" + book if "minute" in m else pool):
            continue
        if pool == "paired":
            raw = sections[w]
        lo, hi = int(info[0]["lo"]), int(info[0]["hi"])

        group_key = w if pool == "paired" else pool
        if group_key not in stored:
            bounds = [
                v[0]
                for k, v in windows.items()
                if k[0] == pool and (pool != "paired" or k[1] == w)
            ]
            first = min(int(r["lo"]) for r in bounds)
            last = max(int(r["hi"]) for r in bounds)
            stored[group_key] = scan(raw, specs, rank(raw, specs), first, last)
        extra = [(p, r) for p, r in stored[group_key] if lo <= p.t < hi]
        original = [unpack(z) for z in signals[pool, w, "base", book]]
        old = [(p, score_old(p, raw[p.s][0], specs[p.s])) for p in original]
        if "minute" in m and minutes is None:
            minutes = load(
                parent, folder / "minute", raw, original + [p for p, _ in extra]
            )
        d = minutes if "minute" in m else raw
        opts = dict((MAIN | MINUTE)[m])
        wait = opts.pop("delay", 0)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        opportunity = {}
        for p, r in old + extra:
            q = delayed(p, raw[p.s][0], hi) if wait else p
            tabs["eligibility"].append(
                dict(
                    pool=pool,
                    window=w,
                    mode=m,
                    arm="input",
                    **asdict(p),
                    **asdict(r),
                    submit=q.t if q else 0,
                )
            )
            if not q:
                continue
            k = q.s, q.t, q.source
            require(k not in opportunity)
            iso = isolate(q, specs, d, rates, opts, hi)
            opportunity[k] = iso
            tabs["isolated"].append(
                dict(pool=pool, window=w, mode=m, arm="diagnostic", **iso)
            )
        for arm in ARMS:
            kept = select(arm, old, extra)
            plans = (
                [q for p in kept if (q := delayed(p, raw[p.s][0], hi))]
                if wait
                else kept
            )
            if arm == "base":
                require(plans == [unpack(z) for z in signals[key]])
            h = {"pool": pool, "window": w, "mode": m, "arm": arm}
            b = run(
                plans,
                d,
                specs,
                rates,
                policy("clock", plans, opts),
                lo,
                hi,
                trade_type=partial(Trade, specs=specs),
                book_type=partial(Slots, quota=False),
            )
            orders([strings(z) for z in b.log], len(b.trades))
            for z in b.trades:
                single = opportunity[z["s"], z["t"], z["source"]]
                require(
                    z["start"] == single["start"]
                    and z["lots"] <= single["lots"] + 1e-10
                    and z["end"] <= single["until"]
                    and z["net"] <= single["envelope"] + 1e-8
                )
                close(z["fill"], single["fill"])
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
                confirm_fill(
                    r, d[s][0], float(specs[s]["tickSz"]), (s, z["t"]) in b.rule.flags
                )
                peak(r, *d[s])
                inspect(r, specs[s], raw[s][0], d[s], {})
            out = [strings(z) for z in b.trades]
            if arm == "base":
                ctrl = row
                ref = out
                orig = [strings(v) for v in b.days]
            comp = h | compare(out, ref, [strings(v) for v in b.days], orig)
            row["offered"] = len(kept)
            row["new_signals"] = sum(p.source in NEW for p in plans)
            row["new_fills"] = sum(z["source"] in NEW for z in b.trades)
            row["new_profit"] = sum(z["net"] for z in b.trades if z["source"] in NEW)
            row["shortfall"] = sum(
                z["profit"] and z["net"] < z["half_net"] - 1e-8 for z in b.trades
            )
            tab_plans = [strings(h | asdict(p) | {"raw_score": p.score}) for p in plans]
            tab_ds = [strings(v) for v in b.decisions.values()]
            refs = {
                (s, str(t), src): strings(iso)
                for (s, t, src), iso in opportunity.items()
            }
            require(
                review_slots(
                    arm, tab_plans, tab_ds, [strings(v) for v in b.log], refs, specs
                )
                == row["replaced"]
            )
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
        if v:
            export(dest / (n + ".csv"), v)


def main(parent, folder, study, dest):
    dest.mkdir()
    pools = (
        "joint",
        "minute_bank",
        "side24",
        "third23",
        "prior20",
        "third24",
        "side21",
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
                first = True
                for sub in dirs:
                    with (sub / path.name).open("rb") as z:
                        if first:
                            first = False
                            header = z.readline()
                            f.write(header)
                        else:
                            require(header == z.readline())
                        shutil.copyfileobj(z, f)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
