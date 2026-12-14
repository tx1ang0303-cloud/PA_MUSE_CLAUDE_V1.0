"""Run all causal synchronized guards in the existing five-slot accounts."""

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
from edge93_signal import Trade
from floor72_run import MAIN, MINUTE
from lock94_data import load as fresh
from pause95_audit import first_touch
from pause95_data import load as side
from pause95_review import compare
from pause95_stock import unpack
from quality97_data import load as blind
from slots99_audit import audit as review_slots
from slots99_isolate import isolate
from swing87_engine import policy
from swing87_more import strings
from sync102_data import load as third
from sync102_limit import EXTRA, Limited, authorize, confirm
from sync102_signal import ARMS, SyncBook, check, partners
from tranche90_audit import inspect
from tranche90_run import totals
from trend91_data import load as transfer
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def confirm_fill(r, a, tick, wait):
    if not wait:
        first_touch(r, a)
        return
    # PA82 waiting: first touch is only an observation. No fills before confirmation.
    t, begin, d = (int(r[k]) for k in ("t", "start", "side"))
    step = 60 if "minute" in r["mode"] else 900
    e, stop = float(r["entry"]), float(r["stop"])
    rows = a[a[:, 0].searchsorted(t) : a[:, 0].searchsorted(begin + step)]
    require(len(rows) * step == begin + step - t and rows[-1, 5] > 0)
    real = rows[rows[:, 5] > 0]
    fav, bad = (2, 3) if d > 0 else (3, 2)
    test = real[d * (real[:, fav] - e) >= 0][0]
    until = (int(test[0]) // 900 + 1) * 900
    require(until <= begin and d * (test[1] - e) <= 0.0005 * e)
    before = real[real[:, 0] < until]
    require(all(d * (before[:, bad] - stop) > 0))
    if d * (before[-1, 4] - e) <= 0:
        first_touch(dict(r, t=str(until)), a)
        return
    after = real[real[:, 0] >= until]
    matches = d * (after[:, bad] - e) <= -tick * (1 - 1e-7)
    require(matches[-1] and not any(matches[:-1]))
    close(e, float(r["fill"]))
    require(bool(int(r["intrabar"])) == (d * (after[-1, 1] - e) > -tick * (1 - 1e-7)))
    if d * (after[-1, bad] - stop) <= 0:
        require(int(r["end"]) == begin + step and r["tag"] in ("gap_stop", "stop"))


def trial(parent, folder, study, dest, job):
    pool = "joint" if job.startswith("minute") else job
    check()
    confirm()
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
    for key, info in windows.items():
        if key[0] != pool:
            continue
        _, w, m, book = key
        if job != (m + "_" + book if "minute" in m else pool):
            continue
        if pool == "paired":
            raw = sections[w]
        lo, hi = int(info[0]["lo"]), int(info[0]["hi"])

        original = [unpack(z) for z in signals[key]]
        if "minute" in m and minutes is None:
            minutes = load(parent, folder / "mcminute", raw, original)
        d = minutes if "minute" in m else raw
        opts = dict((MAIN | MINUTE)[m])
        opts.pop("delay", 0)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        opportunity = {}
        for candidate in original:
            k = candidate.s, candidate.t, candidate.source
            require(k not in opportunity)
            iso = isolate(candidate, specs, d, rates, opts, hi)
            opportunity[k] = iso
            tabs["isolated"].append(
                dict(pool=pool, window=w, mode=m, arm="diagnostic", **iso)
            )
        others = partners(original)
        for p in original:
            tabs["eligibility"].append(
                dict(
                    pool=pool,
                    window=w,
                    mode=m,
                    arm="base",
                    **asdict(p),
                    contacts=" ".join(others[p.s, p.t]),
                )
            )
        quotes = {}
        for arm in ARMS + EXTRA:
            plans = [
                p for p in original if others[p.s, p.t] or arm not in ("pairs", "blend")
            ]
            if arm in EXTRA:
                plans = [p for p in original if (p.s, p.t) in quotes]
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
                book_type=partial(Limited, experiment=arm, quotes=quotes)
                if arm in EXTRA
                else partial(SyncBook, study=arm),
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
                quotes = authorize(b.decisions.values())
                ctrl = row
                ref = out
                orig = [strings(v) for v in b.days]
            comp = h | compare(out, ref, [strings(v) for v in b.days], orig)
            row["offered"] = len(original)
            row["vetoed"] = len(original) - len(plans)
            row["attempts"] = len(b.events)
            row["raised"] = sum(v["action"] == "raised" for v in b.events)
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
            tabs["guards"].extend(h | v for v in b.events)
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
                    if not (sub / path.name).exists() and path.name == "guards.csv":
                        continue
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
