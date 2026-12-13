"""Measure opportunity, cash settled and portfolio reallocation separately."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export
from follow73_run import metrics
from retain76_trade import ARMS, CONTROLS, EPS, Policy, Retain, check
from swing74_run import attribution, delta, details
from value75_more import check as check_source
from value75_more import keep
from value75_panel import POOLS
from value75_run import batches
from verify_minute import require
from wave71_book import run


def replay(z, p, x, data, rates, rule, hi):
    h = Retain(
        p,
        rule,
        float(x["tickSz"]),
        tuple(z[k] for k in ("lots", "u", "risk", "nominal")),
    )
    a = data[0]
    i = a[:, 0].searchsorted(z["start"])
    for t in range(z["start"], hi, rule.bar):
        present = i < len(a) and a[i, 0] == t
        h.step(t, a[i] if present else None, rates.get(t, 0.0), t + rule.bar == hi)
        if h.tag:
            break
        i += int(present)
    require(h.start == z["start"] and h.e == z["fill"])
    if rule.bar == 60:
        require(h.gaps == 0)
    return h.ledger()


def record(k, tabs, book, data, lo, hi):
    totals, month = metrics(book)
    z = book.trades
    added = {}
    for name in (
        "observed_loss",
        "available_loss",
        "cross",
        "weak_at",
        "raised_at",
        "bank",
        "below",
        "request",
    ):
        added[name] = sum(int(bool(row[name])) for row in z)
    added.update(
        harvest_loss=sum(bool(r["bank"]) and r["net"] < -EPS for r in z),
        requested_loss=sum(bool(r["request"]) and r["net"] < -EPS for r in z),
        peak_to_loss=sum(r["net"] for r in z if r["flip"]),
    )
    tabs["accounts"].append(
        {
            **k,
            "names": len(data),
            **totals,
            **details(book, lo, hi),
            "gap_pending": book.reasons["gap"],
            **added,
        }
    )
    tabs["trades"].extend({**k, **v} for v in z)
    tabs["orders"].extend(
        {**k, "base": "", "nominal": "", "risk": "", "reserve": "", **v}
        for v in book.log
    )
    tabs["months"].extend(dict(**k, month=m, net=v) for m, v in month.items())
    if k["window"] in ("full", "recent"):
        tabs["days"].extend({**k, **v} for v in book.days)
    for level in (0.0, 0.25, 0.50, 0.75):
        for field in ("peak", "observed", "available"):
            rows = [r for r in z if r[field] > max(EPS, level * r["price_risk"])]
            losses = [r for r in rows if r["net"] < -EPS]
            tabs["reach"].append(
                dict(
                    **k,
                    level=level,
                    source=field,
                    n=len(rows),
                    losses=len(losses),
                    lost=sum(r["net"] for r in losses),
                    net=sum(r["net"] for r in rows),
                )
            )


def paired(old, new):
    return {
        "s": old["s"],
        "t": old["t"],
        "start": old["start"],
        "fill": old["fill"],
        "lots": old["lots"],
        "old_end": old["end"],
        "end": new["end"],
        "prior": old["net"],
        "net": new["net"],
        "gain": new["net"] - old["net"],
        "old_back": old["back"],
        "back": new["back"],
        "signal": new["request"],
        "bank": new["bank"],
        "before": old["tag"],
        "after": new["tag"],
        "worse": int(new["net"] < -EPS and new["net"] < old["net"] - EPS),
        "added_loss": int(new["net"] < -EPS and old["net"] >= -EPS),
        "saved": int(new["net"] >= -EPS and old["net"] < -EPS),
    }


def attribute(tabs, key, before, current, lookup, specs, data, rates, rule, hi):
    changes = list(delta(before, current))
    info = attribution(changes)
    info.update(
        new_loss=sum(v["group"] == "added" and v["new"] < -EPS for v in changes)
    )
    # Same fill and exact quantity follow identical execution paths. Replay
    # all remaining original fills even if no slot is free in the new book.
    already = {(z["s"], z["t"], z["start"], z["fill"], z["lots"]): z for z in current}
    fixed = []
    for z in before:
        s = z["s"]
        alt = already.get((s, z["t"], z["start"], z["fill"], z["lots"]))
        if alt is None:
            alt = replay(z, lookup[s, z["t"]], specs[s], data[s], rates[s], rule, hi)
        fixed.append(paired(z, alt))
    for label, field in (
        ("fixed_gain", "gain"),
        ("fixed_worse", "worse"),
        ("fixed_added", "added_loss"),
        ("fixed_saved", "saved"),
        ("fixed_back", "back"),
        ("prior_back", "old_back"),
    ):
        info[label] = sum(r[field] for r in fixed)
    info["profit_change"] = sum(r["gain"] for r in fixed if r["prior"] >= -EPS)
    info["loss_change"] = sum(r["gain"] for r in fixed if r["prior"] < -EPS)
    info["reallocation"] = info["gain"] - info["fixed_gain"]
    tabs["impact"].append({**key, **info})
    tabs["paired"].extend({**key, **v} for v in fixed)
    tabs["changes"].extend({**key, **v} for v in changes)


def simulate(root, additional, dest, sample):
    check()
    check_source()
    dest.mkdir()
    tabs = defaultdict(list)
    for w, ps, data, specs, lo, hi, modes in batches(root, additional, sample):
        rates = {s: dict(f) for s, (_, f) in data.items()}
        lookup = {(p.s, p.t): p for p in ps}
        for entry, arms in (("drive", ARMS), ("ref", CONTROLS)):
            plans = [p for p in ps if lo <= p.t < hi and keep(p, entry)]
            for mode, opts in modes.items():
                books = {}
                for arm in arms:
                    key = {
                        "pool": sample,
                        "entry_rule": entry,
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    rule = Policy(policy=arm, **opts)
                    book = run(
                        plans, data, specs, rates, rule, lo, hi, trade_type=Retain
                    )
                    record(key, tabs, book, data, lo, hi)
                    books[arm] = book.trades
                    if arm == "base":
                        continue
                    against = "base" if arm == "guard" else "guard"
                    attribute(
                        tabs,
                        dict(**key, against=against),
                        books[against],
                        book.trades,
                        lookup,
                        specs,
                        data,
                        rates,
                        rule,
                        hi,
                    )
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
