"""Replay two complete books with three alternative residual protections."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from boost92_data import load as annual
from boost92_review import group
from channel101_data import load as blind21
from channel101_minute import load
from climax98_data import load as year24
from compare import export
from edge93_audit import peak
from edge93_data import load as newer
from floor72_run import MAIN, MINUTE
from lock94_data import load as fresh
from pause95_data import load as side
from pause95_review import major, matched
from pause95_stock import unpack
from quality97_data import load as blind
from slots99_book import Slots
from space103_audit import wanted
from space103_data import load as extra
from space103_fee import CLOCKS, Cushion, check, verify
from swing87_engine import policy
from swing87_more import strings
from sync102_data import load as last23
from tranche90_audit import inspect
from tranche90_run import totals
from trend91_data import load as transfer
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close, orders
from wave71_book import run


def trial(parent, folder, windows, signals, trades, ctrl, dest, job):
    pool = "joint" if job.startswith("minute") else job
    check()
    dest.mkdir()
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
    if pool in ("prior20", "third24"):
        raw = extra(folder / pool)
    if pool == "third23":
        raw = last23(folder / "third23")
    for key, info in windows.items():
        if key[0] != pool:
            continue
        _, w, m, book = key
        if job != (m + "_" + book if "minute" in m else pool):
            continue
        if pool == "paired":
            raw = sections[w]
        lo, hi = int(info[0]["lo"]), int(info[0]["hi"])

        if "minute" in m and minutes is None:
            minutes = load(
                parent,
                folder / "minute",
                raw,
                [unpack(z) for r in ("base", "plus") for z in signals[pool, w, m, r]],
            )
        d = minutes if "minute" in m else raw
        opts = dict((MAIN | MINUTE)[m])
        opts.pop("delay", 0)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for key0 in ("base", "plus"):
            k = (pool, w, m, key0)
            ref = ctrl[k][0]
            ts = trades[k]
            base = matched(ts)
            plans = [unpack(z) for z in signals[k]]
            for arm in CLOCKS:
                head = {"pool": pool, "window": w, "mode": m, "book": key0, "arm": arm}
                b = run(
                    plans,
                    d,
                    specs,
                    rates,
                    policy("clock", plans, opts),
                    lo,
                    hi,
                    trade_type=partial(Cushion, specs=specs, clock=arm, tape=d),
                    book_type=partial(Slots, quota=False),
                )
                orders([strings(z) for z in b.log], len(b.trades))
                applied = tried = 0
                for z in b.trades:
                    s = z["s"]
                    r = {**strings(z), "mode": m, "arm": "brake_bank"}
                    peak(r, *d[s])
                    inspect(r, specs[s], raw[s][0], d[s], {})
                    applied += verify(r, d[s], float(specs[s]["tickSz"]), arm)
                    tried += int(r["guards"] != "[]")
                    z["gain"] = z["change"] = 0.0
                row, _ = totals(b)
                del row["gained"], row["retained"]
                for z in b.trades:
                    del z["gain"], z["change"]
                tabs["positions"].extend(head | z for z in b.trades)
                chosen = matched([strings(z) for z in b.trades])
                added = chosen.keys() - base.keys()
                gone = base.keys() - chosen.keys()
                missed = lambda z: (
                    int(z["profit"]) and float(z["net"]) < float(z["half_net"]) - 1e-8
                )
                worse = 0
                for ident in sorted(chosen.keys() | base.keys()):
                    before = base.get(ident)
                    after = chosen.get(ident)
                    if before and after:
                        require(
                            all(
                                before[q] == after[q]
                                for q in ["start", "fill", "side", "stop"]
                            )
                        )
                        worse += int(
                            float(after["net"]) < min(float(before["net"]), 0.0) - 1e-8
                        )
                        if (
                            before["net"] == after["net"]
                            and not missed(before)
                            and not missed(after)
                        ):
                            continue
                    v = after or before
                    tabs["repairs"].append(
                        head
                        | {
                            "s": v["s"],
                            "start": v["start"],
                            "source": v["source"],
                            "before": before["net"] if before else 0.0,
                            "after": after["net"] if after else 0.0,
                            "before_miss": int(bool(before and missed(before))),
                            "after_miss": int(bool(after and missed(after))),
                            "paid": v["half_net"],
                            "end": v["end"],
                            "type": "pair"
                            if before and after
                            else "added"
                            if after
                            else "lost",
                        }
                    )
                close(row["net"], sum(float(x["net"]) for x in chosen.values()))
                flip = sum(
                    float(x["peak"]) > 1e-8 and float(x["net"]) < -1e-8
                    for x in chosen.values()
                )
                changes = {
                    "change_" + name: row[name] - float(ref[name])
                    for name in ("net", "back", "dd", "worst")
                }
                focus = major(pool, w, m) or (
                    pool
                    in ("side23", "side24", "side21", "third23", "third24", "prior20")
                    and m in ("base", "stress")
                )
                tabs["review"].append(
                    head
                    | row
                    | changes
                    | {
                        "major": int(focus),
                        "attempt": tried,
                        "applied": applied,
                        "miss0": sum(missed(x) for x in ts),
                        "miss": sum(missed(x) for x in chosen.values()),
                        "positive_loss": flip,
                        "flip_delta": flip - int(ref["positive_loss"]),
                        "added": len(added),
                        "gone": len(gone),
                        "worse": worse,
                        "new_losses": sum(
                            float(chosen[x]["net"]) < -1e-8 for x in added
                        ),
                    }
                )
    for n, v in tabs.items():
        if v:
            export(dest / (n + ".csv"), v)


def main(parent, folder, study, series, dest):
    dest.mkdir()
    windows = group(study, "windows")
    trades = group(series, "trades")
    ctrl = group(series, "accounts")
    ds = group(series, "decisions")
    signals = {}
    for (p, w, m, _), seq in group(series, "eligibility").items():
        for arm in ("base", "plus"):
            k = p, w, m, arm
            use = wanted(seq, arm)
            signals[k] = [dict(use[z["s"], z["t"]], t=z["t"]) for z in ds[k]]
    jobs = sorted({m + "_" + book if "minute" in m else p for p, _, m, book in windows})
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in jobs]
        with ProcessPoolExecutor(max_workers=5) as process:
            tasks = []
            for job, sub in zip(jobs, dirs):
                pool = "joint" if job.startswith("minute") else job
                subset = [
                    {
                        k: r
                        for k, r in table.items()
                        if k[0] == pool
                        and k[3] in ("base", "plus")
                        and (k[2] + "_bank" if "minute" in k[2] else k[0]) == job
                    }
                    for table in (signals, trades, ctrl)
                ]
                tasks.append(
                    process.submit(trial, parent, folder, windows, *subset, sub, job)
                )
            for task in tasks:
                task.result()
        for name in ("positions", "review", "repairs"):
            with (dest / (name + ".csv")).open("xb") as f:
                header = b""
                for sub in dirs:
                    path = sub / (name + ".csv")
                    if path.exists():
                        with path.open("rb") as stream:
                            if not header:
                                header = stream.readline()
                                f.write(header)
                            else:
                                require(header == stream.readline())
                            shutil.copyfileobj(stream, f)
    print("complete", len(windows) * 6)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
