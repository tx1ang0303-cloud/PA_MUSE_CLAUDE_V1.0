"""Measure opportunity, cash settled and portfolio reallocation separately."""

import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from compare import export
from follow73_run import metrics
from regime79_panel import panels
from retain76_trade import EPS
from scale81_size import ARMS, Plan, Portfolio, check
from scale81_trade import Position
from swing74_run import attribution, delta, details
from value75_more import check as check_source
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_book import run


def replay(z, p, x, data, rates, rule, hi, cls):
    h = cls(
        p,
        rule,
        float(x["tickSz"]),
        tuple(z[k] for k in ("lots", "u", "risk", "nominal")),
    )
    h.info = x
    h.snapshot = (500.0, h.nominal, h.risk, False)
    a = data[0]
    i = a[:, 0].searchsorted(z["start"])
    for t in range(z["start"], hi, rule.bar):
        present = i < len(a) and a[i, 0] == t
        h.step(t, a[i] if present else None, rates.get(t, 0.0), t + rule.bar == hi)
        if h.tag:
            break
        i += int(present)
    require(h.start == z["start"] and h.core.e == z["fill"])
    if rule.bar == 60:
        require(h.core.gaps == 0)
    return h.ledger()


def record(k, tabs, book, data, lo, hi):
    totals, month = metrics(book)
    z = book.trades
    placed = [r for r in z if r["add_opened"]]
    gains = sorted([r["net"] for r in z if r["net"] > 0], reverse=True)
    added = {
        "earned": sum(r["net"] >= 0.01 for r in z),
        "ex3": totals["net"] - sum(gains[:3]),
        "first": sum(r["trim"] == "first" for r in z),
        "take": sum(r["trim"] == "take" for r in z),
        "ready": sum(r["windows"] > 0 for r in z),
        "signals": sum(r["add_signal"] > 0 for r in z),
        "fits": sum(r["add_units"] > 0 for r in z),
        "adds": len(placed),
        "add_wins": sum(r["add_net"] > EPS for r in placed),
        "add_losses": sum(r["add_net"] < -EPS for r in placed),
        "add_net": sum(r["add_net"] for r in placed),
        "early_net": sum(r["early_net"] for r in z),
        "floor_miss": sum(r["net"] < 0.5 * r["add_actual_bank"] - EPS for r in placed),
        "added_red": sum(r["net"] < -EPS for r in placed),
        "add_exposure": sum(
            r["add_price"] * r["add_units"] * (r["add_exited"] - r["add_opened"])
            for r in placed
        )
        / (hi - lo),
    }
    extra = details(book, lo, hi)
    extra["mean_nom"] += added["add_exposure"]
    tabs["accounts"].append(
        {
            **k,
            "names": len(data),
            **totals,
            **extra,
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
        "early_net": new["early_net"],
        "add_net": new["add_net"],
        "status": new["add_status"],
        "trim": new["trim"],
        "add_opened": new["add_opened"],
        "market": new["m"],
        "side": new["side"],
        "prior_peak": old["peak"],
        "peak": new["peak"],
        "old_be": old["be"],
        "old_tp": old["tp"],
        "partial": new["partial"],
        "part": new["part"],
        "last_floor": new["floor"],
        "before": old["tag"],
        "after": new["tag"],
        "worse": int(new["net"] < -EPS and new["net"] < old["net"] - EPS),
        "added_loss": int(new["net"] < -EPS and old["net"] >= -EPS),
        "saved": int(new["net"] >= -EPS and old["net"] < -EPS),
    }


def attribute(tabs, key, before, current, lookup, specs, data, rates, rule, hi, cls):
    changes = list(delta(before, current))
    info = attribution(changes)
    info.update(
        new_loss=sum(v["group"] == "added" and v["new"] < -EPS for v in changes)
    )
    # Isolated replay ignores a portfolio veto when measuring the trade alone. Replay
    # all remaining original fills even if no slot is free in the new book.
    already = {(z["s"], z["t"], z["start"], z["fill"], z["lots"]): z for z in current}
    fixed = []
    for z in before:
        s = z["s"]
        alt = already.get((s, z["t"], z["start"], z["fill"], z["lots"]))
        if alt is None or alt["add_status"] in ("budget", "paused"):
            alt = replay(
                z, lookup[s, z["t"]], specs[s], data[s], rates[s], rule, hi, cls
            )
        pair = paired(z, alt)
        require(
            alt["end"] == z["end"]
            and abs(alt["core_net"] - z["net"]) < EPS
            and abs(pair["gain"] - alt["add_net"] - alt["early_net"]) < EPS
        )
        fixed.append(pair)
    for label, field in (
        ("fixed_gain", "gain"),
        ("fixed_scale", "add_net"),
        ("fixed_early", "early_net"),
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


def simulate(root, additional, fresh, dest, sample, shared=False):
    check()
    check_source()
    groups = (("drive", ARMS), ("ref", ARMS))
    factory, cls = Plan, Position
    if shared:
        from scale81_shared import Shared, check_addendum

        check_addendum()
        groups = groups[:1]
        cls = Shared
    dest.mkdir()
    tabs = defaultdict(list)
    for w, ps, _, data, specs, lo, hi, modes in panels(root, additional, fresh, sample):
        rates = {s: dict(f) for s, (_, f) in data.items()}
        lookup = {(p.s, p.t): p for p in ps}
        for entry, arms in groups:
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
                    rule = factory(choice=arm, **opts)
                    book = run(
                        plans,
                        data,
                        specs,
                        rates,
                        rule,
                        lo,
                        hi,
                        trade_type=cls,
                        book_type=Portfolio,
                    )
                    record(key, tabs, book, data, lo, hi)
                    books[arm] = book.trades
                    if arm == "guard":
                        continue
                    against = "guard"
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
                        cls,
                    )
        print(sample, w, list(modes), flush=True)
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    print({k: len(v) for k, v in tabs.items()}, flush=True)


def main(root, additional, fresh, dest, *, shared=False):
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp:
        dirs = [Path(tmp) / s for s in POOLS]
        with ProcessPoolExecutor(max_workers=3) as jobs:
            check_tasks = [
                jobs.submit(simulate, root, additional, fresh, folder, s, shared)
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
