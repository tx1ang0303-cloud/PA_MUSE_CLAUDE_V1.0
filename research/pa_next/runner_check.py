"""Independent bar-clock, repeated omission and fixed-signal leverage diagnostics."""

import itertools
import sys
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D
from math import fsum
from pathlib import Path

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from clock_study import choose, features, joint
from compare import export, loadcsv
from cushion_panel import at
from edge_budget import shock_rate
from edge_study import flows
from room_transfer import ORIGINS
from runner_guard import ARMS
from runner_ledger import Valuation
from runner_paths import TARGET, datasets, load, manifest
from runner_study import replay
from stage_verify import path
from verify_minute import require, same


def verify(e, a, f, tick, arm):
    path(dict(flows(e), qty=1, net=e["net_r"] * e["unit"]), a, f, 1)
    d = e["side"]
    require(d * (e["stop"] - e["initial_stop"]) >= 0)
    if arm == "halves":
        return
    step = D(str(tick))
    z = 2 * D(str(e["second"])) - D(str(e["half"]))
    level = float(
        (z / step).to_integral_value(rounding=ROUND_FLOOR if d == 1 else ROUND_CEILING)
        * step
    )
    same(level, e["third"])
    possible = level >= tick and d * (level - e["second"]) > 0
    m = at(a, e["entry_time"], e["exit_end"])
    traded = m[(m[:, 5] > 0) & (m[:, 0] < e["exit_end"] - 60)]
    valid = traded[traded[:, 0] >= e["first"]]
    when = 0
    if possible and len(valid) and arm == "fixed":
        when = int(valid[0, 0]) + 60
    elif possible and arm in ("confirm", "both"):
        for left, right in itertools.pairwise(traded):
            if (
                left[0] <= e["entry_time"]
                or left[0] + 60 != right[0]
                or right[0] < e["first"]
            ):
                continue
            if d * (left[4] - left[1]) > 0 and d * right[4] > max(
                d * right[1], d * e["half"], d * left[2 if d == 1 else 3]
            ):
                when = int(right[0]) + 60
                break
    require(when == e["ready"])
    same(e["target"], level if when else e["second"])
    if when:
        later = traded[traded[:, 0] >= when]
        hits = later[d * (later[:, 2 if d == 1 else 3] - e["second"]) >= 0]
        require(e["touched"] == (int(hits[0, 0]) + 60 if len(hits) else 0))
        require(not np.any(d * (later[:, 2 if d == 1 else 3] - level) >= 0))
    for t, kind, before, after in e["levels"]:
        mark = m[(t - e["entry_time"]) // 60 - 1, 4]
        target = e["second"] if kind == "second" else e["half"]
        require(
            t < e["exit_end"]
            and d * (after - before) > 0
            and d * (mark - after) + 1e-9 >= tick
        )
        require(d * (after - target) - 0.0024 * after + 0.0019 * target >= -1e-9)
        if kind == "second":
            require(0 < e["touched"] <= t)


def cross(root, bank):
    tally = 0
    for panel, src, db in datasets(root):
        with StudyTape(src) as tape:
            for k in sorted(db.events["runner"]):
                base = bank["halves"][k]
                d = base["side"]
                s = base["symbol"]
                a, f = tape.prices("range", s)
                tick = float(tape.meta[s]["tickSz"])
                for arm in ARMS if base["first"] else ["halves"]:
                    verify(bank[arm][k], a, f, tick, arm)
                    tally += 1
                if not base["first"] or base["reason"] not in TARGET:
                    continue
                late = bank["confirm"][k]
                t = base["exit_end"] - 60
                mark = a[a[:, 0].searchsorted(t), 4]
                m = at(a, base["entry_time"], base["exit_end"])
                hits = m[
                    (m[:, 5] > 0)
                    & (d * (m[:, 2 if d == 1 else 3] - base["target"]) >= 0)
                ]
                require(len(hits) and hits[0, 0] == t)
                later = at(a, t + 60, late["exit_end"])
                later = later[later[:, 5] > 0]
                locked = bool(
                    any(x[0] == t + 60 and x[1] == "second" for x in late["levels"])
                )
                yield {
                    "panel": panel,
                    "key": k,
                    "symbol": s,
                    "side": d,
                    "at": t,
                    "ready": late["ready"],
                    "first": base["first"],
                    "one": base["half"],
                    "two": base["target"],
                    "three": late["third"],
                    "mark": mark,
                    "inside": int(d * (mark - base["target"]) < 0),
                    "improved_stop": int(locked),
                    "next_open": later[0, 1] if len(later) else "",
                    "end": late["exit_end"],
                    "last": late["final_px"],
                    "reason": late["reason"],
                }
    require(tally == 2403 + 4 * 295)
    print("independent paths", tally, flush=True)


def removals(root, db, book):
    prior = {
        (x["sample"], x["variant"], x["removed"], int(x["fee"]), int(x["extra"])): x
        for x in loadcsv(root / "removed57.csv")
    }
    flags = features(root, root / "extra")
    for pool in ("primary", "reserve"):
        for source, keys in choose(flags, pool).items():
            if source not in ("ny", "shared", "adapted"):
                continue
            for omit in ["", *sorted(keys)]:
                seq = [p for k, p in db.plans.items() if k in keys and k != omit]
                for mode, arm, _, ref, active in replay(
                    db, book, seq, ORIGINS[0], ("first_gain",)
                ):
                    for case, r in active.items():
                        require(
                            omit not in r.bids and r.tx.keys() <= ref[case].tx.keys()
                        )
                        if arm == "halves":
                            old = prior.pop((pool, source, omit, *case))
                            for f in ("net", "n", "dd"):
                                same(old[f], r.v[f])
                        yield dict(
                            sample=pool,
                            variant=source,
                            arm=arm,
                            fee=case[0],
                            extra=case[1],
                            removed=omit,
                            **r.v,
                        )
    require(not prior)


def scale(db, book, rows):
    # Actual signed PnL at each resized, lot-rounded TP3. No changed entry,
    # funding schedule, fill capacity, liquidation or margin tier modelling.
    for pool in ("primary", "recent", "reserve"):
        for arm in ("halves", "confirm"):
            for fee, extra in ((7, 0), (14, 0), (14, 5), (19, 0), (19, 5)):
                part = [
                    x
                    for x in rows
                    if (
                        x["sample"],
                        x["variant"],
                        x["policy"],
                        x["arm"],
                        int(x["fee"]),
                        int(x["extra"]),
                    )
                    == (pool, "ny", "first_gain", arm, fee, extra)
                    and float(x["qty"]) > 0
                ]
                for factor in (1, 2, 3, 5, 10, 20):
                    risks = []
                    bids = []
                    quotes = []
                    for x in part:
                        key = x["key"]
                        p = db.plans[key]
                        qty = float(D(x["qty"]) * factor)
                        face = float(book.tape.meta[p.symbol]["ctVal"])
                        q = book.quote(arm, key, qty, fee, extra)
                        quotes.append(q)
                        risks.append(shock_rate(p, 0.02) * p.entry * 1.001 * qty * face)
                        bids.append(qty * face * q.info["entry"])
                        if factor == 1:
                            same(q.net, x["new"])
                    _, idx = np.unique(
                        np.concatenate([q.times for q in quotes]), return_inverse=True
                    )
                    nav = np.r_[
                        0.0,
                        np.bincount(
                            idx.ravel(),
                            weights=np.concatenate([q.delta for q in quotes]),
                        ).cumsum(),
                    ]
                    same(nav[-1], fsum(q.net for q in quotes))
                    yield {
                        "sample": pool,
                        "arm": arm,
                        "fee": fee,
                        "extra": extra,
                        "factor": factor,
                        "n": len(part),
                        "net": nav[-1],
                        "return_pct": nav[-1] / 5,
                        "dd": max(np.maximum.accumulate(nav) - nav),
                        "worst": min(q.net for q in quotes),
                        "giveback": fsum(q.info["giveback"] for q in quotes),
                        "peak_order": max(bids),
                        "worst_shock": max(risks),
                        "over": sum(y > 1.25 + 1e-8 for y in risks),
                        "extended": sum(q.info["extended"] for q in quotes),
                    }


def run(root, paths, trial, dest, expected=None):
    manifest()
    dest.mkdir()
    bank = load(paths)
    entries = list(cross(root, bank))
    require(len(entries) == 56)
    export(dest / "cross.csv", entries)
    db = joint(root, root / "extra")
    with StudyTape(root) as tape:
        book = Valuation(tape, bank)
        scaled = list(scale(db, book, loadcsv(trial / "paired.csv")))
        export(dest / "scale.csv", scaled)
        removed = list(removals(root, db, book))
        export(dest / "omissions.csv", removed)
        print(len(scaled), len(removed))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
