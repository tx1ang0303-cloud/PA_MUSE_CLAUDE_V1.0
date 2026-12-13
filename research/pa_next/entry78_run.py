"""Build complete entry histories once, then apply only timestamped decisions."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export
from entry78_signal import ARMS, BAR, WITHDRAW, Entry, Position, check, prepare, resolve
from follow73_run import metrics
from swing74_run import attribution, delta, details, indexed
from value75_more import keep
from value75_panel import POOLS
from value75_run import batches
from verify_minute import require
from wave71_book import run


def panels(root, extra, pool):
    common = None
    for w, ps, data, specs, lo, hi, modes in batches(root, extra, pool):
        minute = "minute" in modes
        if minute:
            require(w == "common" and common is not None)
            original = common
        else:
            original = data
            if w == "common":
                common = data
        yield w, ps, original, data, specs, lo, hi, modes


def eligible(r, lookup, data, arm, delay):
    idea = lookup.get((r["s"], r["origin"], r["side"]))
    if not idea or idea.t + delay > r["start"]:
        return False
    if arm not in WITHDRAW:
        return True
    a = data[idea.s][0]
    start, end = a[:, 0].searchsorted([idea.t, r["start"] - BAR + 1])
    for b in a[start:end]:
        if b[5] > 0 and idea.side * (b[4] - idea.level) < 0:
            return False
    return True


def effect(before, new, plans, data, arm, delay):
    lookup = {p.identity: p for p in plans}
    fixed = indexed(before)
    pairs = list(delta(before, new))
    kept = {k for k, r in fixed.items() if eligible(r, lookup, data, arm, delay)}
    for row in pairs:
        k = row["s"], row["origin"], row["side"]
        row["retained"] = int(k in kept)
        if row["group"] == "common":
            require(row["same_fill"] and row["retained"])
    removed = [r for k, r in fixed.items() if k not in kept]
    avoided = sum(-r["net"] for r in removed if r["net"] < 0)
    forgone = sum(r["net"] for r in removed if r["net"] > 0)
    info = attribution(pairs)
    info.update(
        eligible=len(kept),
        blocked=len(removed),
        avoided=avoided,
        forgone=forgone,
        blocked_loss=sum(r["net"] < 0 for r in removed),
        blocked_win=sum(r["net"] > 0 for r in removed),
        fixed_gain=avoided - forgone,
        reallocation=info["gain"] - avoided + forgone,
        new_loss=sum(v["group"] == "added" and v["new"] < -1e-8 for v in pairs),
    )
    return pairs, info


def record(tabs, key, b, data, lo, hi, raw_count):
    totals, ms = metrics(b)
    z = b.trades
    gains = sorted([r["net"] for r in z if r["net"] > 0], reverse=True)
    tabs["accounts"].append(
        {
            **key,
            "names": len(data),
            **totals,
            **details(b, lo, hi),
            "gap_pending": b.reasons["gap"],
            "withdraw": b.reasons["withdraw"],
            "ideas": raw_count,
            "late": sum(r["t"] > r["origin"] for r in z),
            "ex3": totals["net"] - sum(gains[:3]),
            "earned": sum(r["net"] >= 0.01 for r in z),
        }
    )
    tabs["trades"].extend({**key, **r} for r in z)
    tabs["orders"].extend(
        {**key, "base": "", "nominal": "", "risk": "", "reserve": "", **r}
        for r in b.log
    )
    tabs["months"].extend(dict(**key, month=m, net=v) for m, v in ms.items())
    if key["window"] in ("full", "recent"):
        tabs["days"].extend({**key, **r} for r in b.days)


def simulate(root, additional, dest, sample):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, ps, original, data, specs, lo, hi, modes in panels(root, additional, sample):
        raw = [p for p in ps if lo <= p.t < hi]
        cases, info = prepare(raw, original)
        if "minute" not in modes:
            tabs["signals"].extend(dict(pool=sample, window=w, **x) for x in info)
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for entry in ("drive", "ref"):
            sets = {k: [p for p in v if keep(p, entry)] for k, v in cases.items()}
            for mode, opts in modes.items():
                for arm in ARMS:
                    key = {
                        "pool": sample,
                        "entry_rule": entry,
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    rule = Entry(gate=arm, **opts)
                    plans = resolve(sets[arm], original, arm, rule.delay, hi)
                    b = run(
                        plans, data, specs, rates, rule, lo, hi, trade_type=Position
                    )
                    record(tabs, key, b, data, lo, hi, len(sets["guard"]))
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


def main(root, additional, dest):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            check_tasks = [
                jobs.submit(simulate, root, additional, folder, s)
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
