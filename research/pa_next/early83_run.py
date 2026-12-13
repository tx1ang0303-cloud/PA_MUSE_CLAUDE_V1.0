"""Independent five-slot accounts. Outcome classifications run only on completed trades."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from channel82_run import record
from compare import export
from early83_defense import EXTRA, replay
from early83_defense import validate as plus
from early83_minute import load
from early83_signal import ARMS, check, choose, generate, simulate
from floor72_run import MAIN, MINUTE, STANDARD
from regime79_panel import tails
from swing74_data import EXTRA as MONTHS
from swing74_data import extra
from trend70_data import JOIN, LAST, START, day
from trend70_run import PERIODS
from value75_more import archives
from value75_more import check as validate
from value75_panel import POOLS, panel, rank
from verify_minute import require
from wave71_history import WINDOWS, archive
from wave71_rank import FOUR


def archives_for(parent, specs, pool):
    a = parent / "raw/baseline"
    if pool == "original":
        for w, (t, u, *_) in WINDOWS.items():
            z, r = archive(a / "parent/pa71/history", w, specs)
            yield w, z, r, day(t), day(u)
        for w in MONTHS:
            z, r, lo, hi = extra(a / "extra", specs, w)
            yield w, z, r, lo, hi
    elif pool == "outside":
        yield from archives(parent / "raw/outside", specs)
    else:
        for w, _, d, _, _, lo, hi, _ in tails(parent / "fresh", specs):
            yield w, d, rank(d, specs), lo, hi


def panels(parent, additional, pool):
    data, specs, ranks = panel(parent / "raw/baseline", parent / "raw/outside", pool)
    plans = generate(data, specs, ranks, START, LAST)
    for w, (lo, hi) in PERIODS.items():
        yield w, data, data, specs, [p for p in plans if lo <= p.t < hi], lo, hi, MAIN
    for w, z, r, lo, hi in archives_for(parent, specs, pool):
        yield w, z, z, specs, generate(z, specs, r, lo, hi), lo, hi, STANDARD
    ps = [p for p in plans if p.t < JOIN]
    yield "common", data, data, specs, ps, START, JOIN, STANDARD
    minutes = load(parent, additional, data, [p for a in ARMS for p in choose(ps, a)])
    yield "common", data, minutes, specs, ps, START, JOIN, MINUTE


def outcome(r, raw, hi):
    if r["hours"] == 4:
        return "regular"
    end = r["t"] + (4 - r["hours"]) * 3600
    a = raw[r["s"]][0]
    b = a[a[:, 0].searchsorted(end - FOUR) : a[:, 0].searchsorted(end)]
    if end > hi or len(b) != 16:
        return "unknown"
    c = b[b[:, 5] > 0][-1, 4]
    return "held" if r["side"] * (c - r["level"]) > 0 else "failed"


def compare(x, y):
    def indexed(t):
        rows = {(r["s"], r["drive"], r["side"]): r for r in t}
        require(len(rows) == len(t))
        return rows

    a, b = indexed(x), indexed(y)
    for i in sorted(a.keys() | b.keys()):
        p, q = a.get(i, {}), b.get(i, {})
        prior = p.get("net", 0)
        now = q.get("net", 0)
        common = bool(p and q)
        fixed = now * p["lots"] / q["lots"] if common else 0.0
        yield {
            "s": i[0],
            "drive": i[1],
            "side": i[2],
            "market": (p or q)["m"],
            "old_t": p.get("t", 0),
            "new_t": q.get("t", 0),
            "old": prior,
            "new": now,
            "gain": now - prior,
            "match": "both" if common else "omitted" if p else "added",
            "earlier": int(common and q["t"] < p["t"]),
            "same_size": fixed - prior if common else 0.0,
            "resize": now - fixed if common else 0.0,
            "worse": int(common and prior < -1e-8 and now < prior - 1e-8),
            "turned": int(common and prior >= -1e-8 and now < -1e-8),
            "fresh": int(not p and now < -1e-8),
        }


def trial(parent, additional, dest, pool, defense=False):
    if defense:
        plus()
    arms = ("burst", *EXTRA) if defense else ARMS
    check()
    validate()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, raw, d, specs, all_plans, lo, hi, modes in panels(parent, additional, pool):
        selections = {arm: choose(all_plans, arm) for arm in ARMS}
        if "minute" not in modes:
            for p in all_plans:
                tabs["signals"].append(dict(pool=pool, window=w, **asdict(p)))
        rates = {s: dict(f) for s, (_, f) in d.items()}
        for mode, kw in modes.items():
            ref = {}
            for arm in arms:
                ps = selections["burst" if arm in EXTRA else arm]
                k = {
                    "pool": pool,
                    "entry_rule": "drive",
                    "window": w,
                    "mode": mode,
                    "arm": arm,
                }
                b = (replay if arm in EXTRA else simulate)(
                    ps, d, specs, rates, arm, lo, hi, kw
                )
                if "minute" in mode:
                    require(
                        not b.reasons["gap"] and not any(r["gaps"] for r in b.trades)
                    )
                for r in b.trades:
                    if defense and arm == "burst":
                        r.update(failure_at=0, defend_at=0, default_cut=0)
                    r["anchor"] = 0
                    r["finish4"] = outcome(r, raw, hi)
                record(tabs, k, b, d, lo, hi)
                z = [r for r in b.trades if r["hours"] < 4]
                tabs["accounts"][-1].update(
                    early=len(z),
                    early_net=sum(r["net"] for r in z),
                    premature=sum(
                        r["start"] < r["t"] + (4 - r["hours"]) * 3600 for r in z
                    ),
                    failed=sum(r["finish4"] == "failed" for r in z),
                    failed_net=sum(r["net"] for r in z if r["finish4"] == "failed"),
                )
                for name, prior in ref.items():
                    tabs["changes"].extend(
                        dict(**k, against=name, **v) for v in compare(prior, b.trades)
                    )
                if arm in (("burst",) if defense else ("guard", "clock")):
                    ref[arm] = b.trades
        print(pool, w, list(modes), flush=True)
    for name, z in tabs.items():
        export(dest / (name + ".csv"), z)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(parent, additional, dest, defense=False):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            tasks = [
                jobs.submit(trial, parent, additional, folder, pool, defense)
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
    main(
        *map(Path, sys.argv[1:4]),
        defense={(): False, ("--defense",): True}[tuple(sys.argv[4:])],
    )
