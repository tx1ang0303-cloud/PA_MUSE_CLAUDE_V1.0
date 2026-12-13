"""Exit attribution, additional stress and an independent start-date audit for PA50."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from chain_check import verify_positions
from chain_study import iso
from compare import export, loadcsv
from context50 import VARIANTS
from context_checks import audit_fit, check_data, realized
from context_study import protocol
from opening_paths import read
from opening_review import review
from opening_study import POOLS, Accounts
from protect_review import select
from protect_study import FEES
from recent_inputs import END, SHIFT
from room_review import keyed
from room_stats import placebo
from slice_study import FILTERS, inputs
from verify_minute import require, same


def active(row, name):
    if name == "clean":
        return row["clean"] == "1"
    if name == "hold_only":
        return row["hold"] == "1"
    if name in ("selective", "positive_sync"):
        return row["accept"] == "1"
    return True


def normal(row, name):
    if name in ("forecast", "selective"):
        return row["choose"] == "1"
    if name in ("context", "clean", "hold_only"):
        return row["hold"] == "1"
    return name == "union"


def controls(folder, prior):
    for name in ("trades", "accounts", "orders", "starts", "periods", "plans", "weeks"):
        p = prior / (name + ".csv")
        if not p.exists():
            require(not (folder / p.name).exists())
            continue
        before = loadcsv(p)
        after = loadcsv(folder / p.name)
        for v, source in (("union", "union"), ("sync", "slice_sync")):
            a = select(after, variant=v)
            b = select(before, variant=source)
            for x, y in zip(a, b, strict=True):
                require(x.keys() == y.keys())
                for k in x.keys() - {"variant", "trial"}:
                    if x[k] != y[k]:
                        same(x[k], y[k])


def contrast(folder, prior, source, rows, exits, rule, origins):
    matched, totals, random = [], [], []
    rng = np.random.default_rng(5010)
    for pool in POOLS:
        for bp in FEES:
            part = f"{pool}_{bp}"
            controls(folder / part, prior / part)
            trades = loadcsv(folder / part / "trades.csv")
            accounts = loadcsv(folder / part / "accounts.csv")
            base = select(trades, variant="union")
            sync = keyed(select(trades, variant="sync"))
            for name in VARIANTS:
                tag = {"variant": name, "sample": pool, "fee": bp}
                (stats,) = select(accounts, variant=name)
                actual = keyed(select(trades, variant=name))
                pieces = []
                for old in base:
                    k = old["key"]
                    r = rows[k]
                    y = exits[name][k]
                    unit = float(old["risk"])
                    z = actual.get(k)
                    raw = float(old["net"])
                    same(realized(exits["union"][k], bp, False) * unit, raw)
                    half = realized(exits["sync"][k], bp, False) * unit
                    regular = int(normal(r, name))
                    keep = int(active(r, name))
                    chosen = raw if regular else half
                    same(chosen, realized(y, bp, False) * unit)
                    if z is not None:
                        require(keep)
                        same(
                            float(z["net"]),
                            chosen * float(z["qty"]) / float(old["qty"]),
                        )
                        same(y["final_px"], z["final_px"])
                        same(y["exit_end"], z["exit_end"])
                    x = dict(
                        **tag,
                        key=k,
                        stamp=r["stamp"],
                        symbol=r["symbol"],
                        market=r["market"],
                        family=r["family"],
                        admitted=keep,
                        ordinary=regular,
                        raw=raw,
                        half=half,
                        chosen=chosen,
                        included=chosen * keep,
                        actual=float(z["net"]) if z else 0.0,
                        filled=int(z is not None),
                        before_qty=old["qty"],
                        after_qty=z["qty"] if z else 0,
                        hold_delta=chosen - half,
                        cut_delta=(keep - 1) * chosen,
                        lost_more=int(keep and chosen < min(0, half) - 1e-8),
                    )
                    pieces.append(x)
                    matched.append(x)

                def total(f, items=pieces):
                    return fsum(x[f] for x in items)

                same(len(actual), stats["n"])
                same(total("actual"), stats["net"])
                same(
                    total("half") + total("hold_delta") + total("cut_delta"),
                    total("included"),
                )
                extra = fsum(
                    float(z["slip"])
                    + (
                        float(z["units"]) * 0.00025 * float(z["trim_px"])
                        if exits[name][k].get("slice_time")
                        else 0.0
                    )
                    for k, z in actual.items()
                )
                stressed = fsum(
                    realized(exits[name][k], bp) * float(z["risk"])
                    for k, z in actual.items()
                )
                same(total("actual") - extra, stressed)
                totals.append(
                    dict(
                        **tag,
                        n=len(actual),
                        ordinary=sum(normal(rows[k], name) for k in actual),
                        raw=total("raw"),
                        half=total("half"),
                        management=total("hold_delta"),
                        blocked=total("cut_delta"),
                        allocation=total("actual") - total("included"),
                        net=total("actual"),
                        after_slip=stressed,
                        matched_worse=total("lost_more"),
                        worse_sync=sum(
                            float(z["net"])
                            < min(0, float(sync[k]["net"]) if k in sync else 0) - 1e-8
                            for k, z in actual.items()
                        ),
                        additional_flips=sum(
                            float(z["net"]) < 0
                            and float(z["peak"]) > 1e-8
                            and not (
                                k in sync
                                and float(sync[k]["net"]) < 0
                                and float(sync[k]["peak"]) > 1e-8
                            )
                            for k, z in actual.items()
                        ),
                    )
                )
                if bp != 14 or name not in ("context", "forecast"):
                    continue
                sample = []
                chosen = []
                for k, r in rows.items():
                    if (
                        int(r["stamp"]) < (SHIFT if pool == "recent" else origins[0])
                        or ((int(r["rank"]) > 12) != (pool == "reserve"))
                        or (rule != "union" and not int(r["positive"]))
                        or k not in exits["union"]
                    ):
                        continue
                    delta = realized(exits["union"][k], 14, False) - realized(
                        exits["sync"][k], 14, False
                    )
                    sample.append(dict(r, net_r=delta))
                    chosen.append(normal(r, name))
                n = sum(chosen)
                average = (
                    fsum(
                        r["net_r"] for r, yes in zip(sample, chosen, strict=True) if yes
                    )
                    / n
                    if n
                    else None
                )
                random.append(
                    dict(
                        **tag,
                        available=len(sample),
                        held=n,
                        mean_delta=average,
                        **placebo(sample, chosen, rng),
                    )
                )
    export(source / "paired.csv", matched)
    export(source / "effects.csv", totals)
    export(source / "placebo.csv", random)


def persistence(tape, folder, output, rows, exits, origins):
    """One common 91-day evaluation, retaining the book built since each earlier origin."""
    db = read(folder)
    starts = loadcsv(folder / "primary_14" / "starts.csv")
    recent = loadcsv(folder / "recent_14" / "accounts.csv")
    cohort = []
    book = {}
    for name in VARIANTS:
        seq = [
            p
            for k, p in db.plans.items()
            if p.end >= origins[0]
            and int(rows[k]["rank"]) <= 12
            and int(rows[k]["positive"])
            and active(rows[k], name)
        ]
        v = SimpleNamespace(
            seq=seq,
            pending=db.pending,
            rank=None,
            entries={p.key: exits[name][p.key] for p in seq if p.key in exits[name]},
        )
        runner = Accounts({"variant": name, "sample": "recent"}, book, -1)
        for start in [t for t in origins if t < SHIFT] + [SHIFT]:
            fills, orders, _, counts, _money, cash = runner(db, tape, v, 14, start)
            times, nav, _, _ = verify_positions(
                fills, v.entries, tape, db.series, 14, cash, bounds=(start, END)
            )
            if start == SHIFT:
                (match,) = select(recent, variant=name)
            else:
                (match,) = select(starts, variant=name, start=iso(start))
            same(match["net"], nav[-1] - 500)
            same(match["n"], len(fills))
            same(match["slots"], counts["peak_slots"])
            z = nav[times <= SHIFT][-1]
            active_at_boundary = sum(
                x["entry_time"] < SHIFT < x["exit_end"] for x in fills
            )
            new = [x for x in fills if x["entry_time"] >= SHIFT]
            change = float(nav[-1] - z)
            if not active_at_boundary:
                same(change, fsum(x["net"] for x in new))
            live = nav[times >= SHIFT]
            segment = np.r_[z, live]
            cohort.append(
                {
                    "variant": name,
                    "start": iso(start),
                    "prior": int(start < SHIFT),
                    "opening": float(z),
                    "at_boundary": active_at_boundary,
                    "signals": sum(p.end >= SHIFT for p in seq),
                    "base_reservations": sum(
                        t >= SHIFT for t, _, _ in book[start][0].values()
                    ),
                    "orders": sum(x["signal"] >= SHIFT for x in orders),
                    "n": len(new),
                    "stock": sum(x["market"] == "stock" for x in new),
                    "net": change,
                    "pct": 100 * change / z,
                    "dd": float(max(np.maximum.accumulate(segment) - segment)),
                    "cash_end": float(nav[-1]),
                }
            )
    export(output / "windows.csv", cohort)


def panel_audit(pa48, pa49, study, dest, layout):
    panel, src, prev, folder, origins = layout
    dest.mkdir()
    with StudyTape(src) as tape:
        rows, bank = check_data(src, prev, pa49 / panel, folder, tape, pa48 / "result")
        train = keyed(loadcsv(study / "result" / "decisions.csv"))
        old = json.loads((pa49 / "result" / "exits.json").read_text())
        audit_fit(rows, loadcsv(folder / "training.csv"), train, old)
        exits = {
            n: {
                k: bank["union" if normal(rows[k], n) else "slice_sync"][k]
                for k in bank["union"]
            }
            for n in VARIANTS
        }
        for rule in FILTERS:

            def admit(p, record, label, rule=rule):
                r = rows[p.key]
                return (
                    p.end >= origins[0]
                    and (rule == "union" or bool(int(r["positive"])))
                    and active(r, label)
                )

            root = folder / rule
            for path in ("signals.csv", "rank.csv", "paths.json"):
                require((prev / path).read_bytes() == (root / path).read_bytes())
            review(
                src,
                root,
                dest / rule,
                variants=VARIANTS,
                admit=admit,
                strict=True,
                origins=origins,
                exit_book=exits,
            )
            contrast(root, pa49 / panel / rule, dest / rule, rows, exits, rule, origins)
            if rule == "positive_free":
                persistence(tape, root, dest / rule, rows, exits, origins)
        print(panel, "independent checks passed", flush=True)


def audit(pa48, pa49, study, dest, expected=None):
    protocol()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ProcessPoolExecutor(max_workers=3) as pool,
    ):
        jobs = [
            pool.submit(panel_audit, pa48, pa49, study, dest / item[0], item)
            for item in inputs(pa48, study, Path(temp))
        ]
        for job in jobs:
            job.result()
    if expected is not None:
        require(inventory(expected) == inventory(dest))
        print("PA50 audits identical")


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        raise SystemExit("context_review.py PA48 PA49 STUDY AUDIT [EXPECTED]")
    audit(*map(Path, sys.argv[1:]))
