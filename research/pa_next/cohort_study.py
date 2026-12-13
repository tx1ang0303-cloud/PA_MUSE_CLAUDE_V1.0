"""PA64. Rank new signals in a single chronological, six-cost simulation."""

import sys
from collections import defaultdict
from itertools import groupby
from math import fsum, inf, isfinite, nextafter
from pathlib import Path
from types import SimpleNamespace

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import compare
from chain_study import iso
from cohort_fit import ARMS, manifest
from compare import loadcsv
from equity_study import details
from older_study import limits, segments
from probe_study import windows
from quota_check import check_state
from quota_stream import CASES, Balance, Tape, least_pair, reconcile, schedule
from room_forecast import cutoff
from rotate_stream import reference
from rotate_study import control, ledger, panel_data, parallel
from verify_minute import require, same

MODES = ("main", "wide", "main_min", "wide_min")


def signals(db, rows, group, panel):
    panels = ("ny", "extra") if panel == "shared" else (panel,)
    data = {}
    for r in rows:
        if r["group"] != group or r["panel"] not in panels or not int(r["pattern"]):
            continue
        k = r["key"]
        p = db.plans[k]
        require(
            k not in data
            and p.symbol == r["symbol"]
            and p.market == r["market"]
            and p.end == int(r["stamp"])
            and p.expiry == p.end + 900
            and int(r["cutoff"]) == cutoff(p.end)
            and 1 <= int(r["rank"]) <= 24
        )
        data[k] = r
    seq = [p for p in db.plans.values() if p.key in data]
    require(
        len(seq) == len(data) and [p.end for p in seq] == sorted(p.end for p in seq)
    )
    return seq, data


def ranking(r, arm):
    if (
        arm not in ARMS
        or int(r["pattern"]) != 1
        or int(r[arm]) != 1
        or int(r["n"]) < 15
        or int(r["cutoff"]) != cutoff(int(r["stamp"]))
    ):
        raise ValueError("not an available signal")
    stem = "matched" if arm in ("shape", "shape_rank") else "std"
    value = float(r[stem + "_value"])
    risk = float(r[stem + "_risk"])
    unit = float(r["ratio"])
    rank = int(r["rank"])
    if not (0 <= risk <= 1 and isfinite(value) and 0 < unit <= 1 and 1 <= rank <= 24):
        raise ValueError("invalid score")
    if arm not in ("either", "shape_rank", "quintile") and value <= 0:
        raise ValueError("nonpositive order")
    return (-value * unit, risk, rank, r["key"])


def baseline(db, book, seq, s, t):
    old = [
        p
        for p in seq
        if int(s[p.key]["rank"]) <= 12 and s[p.key]["old_cause"] == "pass"
    ]
    keep = {p.key for p in old if int(s[p.key]["dual"])}
    return reference(db, book, old, keep, t)


def qualify(seq, s, t, mode, arm):
    if arm not in ARMS or mode not in MODES:
        raise ValueError("unknown replay")
    return [
        p
        for p in seq
        if p.end >= t
        and int(s[p.key][arm])
        and (mode.startswith("wide") or int(s[p.key]["rank"]) <= 12)
    ]


def replay(db, book, seq, s, t, mode, arm):
    block = qualify(seq, s, t, mode, arm)
    return allocate(db, book, block, s, t, mode, lambda p: ranking(s[p.key], arm))


def allocate(db, book, block, s, t, mode, priority):
    """Chronological execution shared by research arms with different forecasts."""
    if mode not in MODES or not callable(priority):
        raise ValueError("unknown replay or ranking")
    engine = Tape(db, book)
    meta = book.tape.meta
    books = {c: Balance() for c in CASES}
    bids = {}
    issued = []
    saved = []
    log = []
    for now, batch in groupby(block, key=lambda p: p.end):
        held = engine.advance(now, books)
        require(now >= t)
        order = sorted(batch, key=priority)
        done = False
        for pos, p in enumerate(order):
            k = p.key
            signal = s[k]
            price = db.caps[k]
            pair, amount = least_pair(p, meta[p.symbol])
            if mode.endswith("_min"):
                price = min(price, nextafter(amount, inf))
            picked, sizes, rows = schedule(
                now,
                [p],
                held,
                meta,
                db.guards,
                {k: 0.0 if done else price},
                books,
                "reserve",
                band=True,
            )
            (r,) = rows
            reason = "lower_priority" if done else r["why"]
            if picked:
                require(
                    not done and len(picked) == 1 and reason == "ok" and k not in bids
                )
                q, cost, used = sizes[k]
                if mode.endswith("_min"):
                    same(q, pair)
                done = True
                bids[k] = (now, used, q)
                engine.issue(picked[0], q, cost, used)
                issued.append(p)
                saved.append(r)
            log.append(
                {
                    "key": k,
                    "stamp": now,
                    "rank": signal["rank"],
                    "symbol": p.symbol,
                    "market": p.market,
                    "batch": len(order),
                    "position": pos + 1,
                    "value": -priority(p)[0],
                    "cause": reason,
                    "qty": r["qty"],
                    "held": r["held"],
                    "pair": r["pair"],
                    "need": r["pair_risk"],
                    "room": r["each"],
                    "floor": r["floor"],
                    "balance": r["balance"],
                    "mixed": r["mixed"],
                }
            )
    engine.advance(max(t, engine.clock, *engine.events) + 60, books)
    require(not engine.events)
    state = SimpleNamespace(bids=bids, fills=engine.fills, rows=saved, books=books)
    check_state(db, book, state)
    results = reconcile(db, book, issued, t, state)
    return results, log


def work(root, fit, group, panel):
    db, folder = panel_data(root, group, panel)
    seq, s = signals(db, loadcsv(fit / "calls.csv"), group, panel)
    verify = control(root, group, panel)
    out = defaultdict(list)
    with StudyTape(folder) as tape:
        book = ledger(root, db, tape, group)
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = (
                bounds[:-1] if panel == "ny" and group != "history" else [bounds[0]]
            )
            for i, t in enumerate(starts):
                base = baseline(db, book, seq, s, t)
                for c, v in base.items():
                    saved = verify.pop((pool, iso(t), *c))
                    for f, w in v.v.items():
                        same(w, saved[f])
                for mode, arm in [("main", "base")] + [
                    (m, a) for m in MODES for a in ARMS
                ]:
                    runs, logs = (
                        (base, [])
                        if arm == "base"
                        else replay(db, book, seq, s, t, mode, arm)
                    )
                    tag = {
                        "group": group,
                        "panel": panel,
                        "pool": pool,
                        "arm": arm,
                        "mode": mode,
                    }
                    if not i:
                        out["trace"].extend(
                            dict(**tag, **x, entered=int(x["key"] in runs[14, 0].tx))
                            for x in logs
                        )
                    for c, r in runs.items():
                        stamp = dict(**tag, fee=c[0], extra=c[1])
                        old = base[c]
                        changes = compare(
                            old, r, stamp, out["delta"] if not i else None
                        )
                        back = fsum(
                            max(
                                0.0,
                                z["giveback"] - old.tx.get(k, {}).get("giveback", 0.0),
                            )
                            for k, z in r.tx.items()
                        )
                        out["accounts"].append(
                            dict(
                                **stamp,
                                start=iso(t),
                                end=iso(bounds[-1]),
                                **r.v,
                                **changes,
                                shift=r.v["net"] - old.v["net"],
                                more_back=back,
                            )
                        )
                        if len(starts) > 1:
                            out["restart"].extend(
                                windows(
                                    r.t, r.nav, list(r.tx.values()), stamp, starts, i
                                )
                            )
                        if i:
                            continue
                        out["trades"].extend(
                            dict(**x, rank=s[x["key"]]["rank"])
                            for x in details(stamp, db, book, r)
                        )
                        blocks = list(segments(r, stamp, bounds))
                        same(fsum(x["net"] for x in blocks), r.v["net"])
                        out["monthly"].extend(blocks)
    require(not verify)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def run(root, fit, dest, expected=None):
    manifest()
    parallel(root, fit, dest, work)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
