"""Paired account replay with an unchanged PA57 reservation ceiling."""

import sys
from collections import defaultdict
from itertools import pairwise
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from chain_study import iso
from clock_study import POOLS, choose, features, joint
from compare import export, loadcsv
from probe_study import windows
from room_transfer import ORIGINS
from runner_guard import ARMS
from runner_ledger import Valuation, agree, cycle
from runner_paths import load, manifest
from step_study import origin
from verify_minute import require, same

MODES = ("original", "one_r", "first_gain")


def replay(db, book, seq, start, modes=MODES):
    raw = cycle(db, book, seq, "halves", start, "original")
    rawcaps = {a: r.bids for a, r in raw.items()}
    for mode in modes:
        initial = (
            raw
            if mode == "original"
            else cycle(db, book, seq, "halves", start, mode, rawcaps)
        )
        ref = agree(db, book, seq, "halves", start, mode, initial)
        caps = {c: r.bids for c, r in ref.items()}
        for arm in ARMS:
            # A change to an exit can only affect later reservations once
            # the first different exit occurs. Unchanged sales can be reused.
            old = ref[14, 0]
            unchanged = all(
                book.quote(arm, k, x["qty"], 14, 0).sales == old.prices[k].sales
                for k, x in old.tx.items()
            )
            active = (
                ref
                if unchanged
                else agree(
                    db,
                    book,
                    seq,
                    arm,
                    start,
                    mode,
                    cycle(db, book, seq, arm, start, mode, caps),
                )
            )
            yield mode, arm, initial, ref, active


def compare(book, arm, case, old, new, tag, tables, detail):
    require(new.tx.keys() <= old.tx.keys() and new.bids.keys() <= old.bids.keys())
    differences = []
    for k, x in old.tx.items():
        qty = x["qty"]
        y = new.tx.get(k, {"qty": 0, "net": 0.0})
        q = book.quote(arm, k, qty, *case)
        require(y["qty"] <= qty)
        d = {
            "direct": q.net - x["net"],
            "missed": 0.0 if y["qty"] else -q.net,
            "resized": y["net"] - q.net if y["qty"] else 0.0,
            "dropped": int(not y["qty"]),
            "cut": int(0 < y["qty"] < qty),
            "larger": int(y["net"] < min(x["net"], 0.0) - 1e-8),
            "worse": int(y["net"] < x["net"] - 1e-8),
            "better": int(y["net"] > x["net"] + 1e-8),
        }
        differences.append(d)
        if detail:
            tables["paired"].append(
                dict(
                    **tag,
                    key=k,
                    symbol=x["symbol"],
                    market=x["market"],
                    side=x["side"],
                    entry_time=x["entry_time"],
                    entry=x["entry"],
                    old_qty=qty,
                    qty=y["qty"],
                    old=x["net"],
                    fixed=q.net,
                    new=y["net"],
                    old_end=x["exit_end"],
                    new_end=y.get("exit_end", ""),
                    before=x["reason"],
                    after=y.get("reason", ""),
                    prior_peak=x["peak"],
                    peak=y.get("peak", ""),
                    prior_back=x["giveback"],
                    giveback=y.get("giveback", ""),
                    runner=y.get("runner", ""),
                    first=y.get("first", ""),
                    second=y.get("second", ""),
                    third=y.get("third", ""),
                    **d,
                )
            )
            if k in new.tx and case == (14, 0):
                for t, n, px, why in new.prices[k].sales:
                    tables["sales"].append(
                        dict(**tag, key=k, time=t, qty=n, price=px, why=why)
                    )
    sums = {
        k: fsum(x[k] for x in differences)
        for k in [
            "direct",
            "missed",
            "resized",
            "dropped",
            "cut",
            "larger",
            "worse",
            "better",
        ]
    }
    same(new.v["net"] - old.v["net"], sums["direct"] + sums["missed"] + sums["resized"])
    return sums


def fetch(root):
    fields = "sample variant policy"
    result = {}
    for name, rest in (
        ("agreed", " start fee extra"),
        ("orders", " key"),
        ("monthly", " start"),
    ):
        cols = (fields + rest).split()
        values = {}
        for x in loadcsv(root / "aligned" / (name + ".csv")):
            if x["policy"] in MODES:
                key = tuple(x[f] for f in cols)
                require(key not in values)
                values[key] = x
        result[name] = values
    return result


def checks(prior, name, key, values):
    row = prior[name].pop(key)
    for f, x in values.items():
        if x == "":
            require(row[f] == "")
        else:
            same(row[f], x)


def process(root, db, flags, book, tables):
    prior = fetch(root)
    for pool in POOLS:
        starts, _ = origin("both", pool, ORIGINS)
        chosen = choose(flags, pool)
        for source in ("ny", "shared", "adapted"):
            for i, start in enumerate(starts):
                seq = [
                    p
                    for k, p in db.plans.items()
                    if k in chosen[source] and p.end >= start
                ]
                for mode, arm, initial, ref, active in replay(db, book, seq, start):
                    ctrl = arm == "halves"
                    key = pool, source, mode
                    panel = {
                        "sample": pool,
                        "variant": source,
                        "policy": mode,
                        "arm": arm,
                    }
                    for case, r in active.items():
                        fee, extra = case
                        tag = dict(**panel, fee=fee, extra=extra)
                        raw = initial[case]
                        v = r.v
                        delta = compare(
                            book, arm, case, ref[case], r, tag, tables, not i
                        )
                        tables["accounts"].append(
                            dict(**tag, start=iso(start), **v, **delta)
                        )
                        if ctrl:
                            same_fields = {
                                k: v[k]
                                for k in [
                                    "orders",
                                    "n",
                                    "net",
                                    "worst",
                                    "dd",
                                    "first",
                                    "second",
                                    "breaches",
                                ]
                            }
                            if not extra:
                                same_fields.update(
                                    flips=v["flips"], giveback=v["giveback"]
                                )
                            checks(
                                prior,
                                "agreed",
                                (*key, iso(start), str(fee), str(extra)),
                                dict(
                                    **same_fields,
                                    raw=raw.v["net"],
                                    raw_orders=raw.v["orders"],
                                    raw_n=raw.v["n"],
                                ),
                            )
                        if pool != "recent":
                            tables["windows"].extend(
                                windows(
                                    r.t, r.nav, list(r.tx.values()), tag, ORIGINS, i
                                )
                            )
                        if i or case != (14, 0):
                            continue
                        if ctrl:
                            for p in seq:
                                k = p.key
                                checks(
                                    prior,
                                    "orders",
                                    (*key, k),
                                    {
                                        "prior": raw.bids.get(k, [0, 0, 0])[2],
                                        "qty": r.bids.get(k, [0, 0, 0])[2],
                                        "net": r.tx.get(k, {}).get("net", ""),
                                        "pre": raw.tx.get(k, {}).get("net", ""),
                                    },
                                )
                        if pool != "recent":
                            for a, b in pairwise(ORIGINS):
                                z = {
                                    "n": sum(
                                        a <= x["entry_time"] < b for x in r.tx.values()
                                    ),
                                    "net": float(
                                        r.nav[r.t <= b][-1] - r.nav[r.t <= a][-1]
                                    ),
                                }
                                tables["monthly"].append(dict(**tag, start=iso(a), **z))
                                if ctrl:
                                    checks(prior, "monthly", (*key, iso(a)), z)
            print(pool, source, flush=True)
    require(not any(prior.values()))


def run(root, paths, dest, expected=None):
    manifest()
    dest.mkdir()
    tables = defaultdict(list)
    with StudyTape(root) as tape:
        process(
            root,
            joint(root, root / "extra"),
            features(root, root / "extra"),
            Valuation(tape, load(paths)),
            tables,
        )
    for name, rows in sorted(tables.items()):
        export(dest / (name + ".csv"), rows)
        print(name, len(rows))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
