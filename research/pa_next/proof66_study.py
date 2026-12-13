"""PA66 account experiment. No trading endpoints or new order permissions."""

import sys
from collections import defaultdict
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from chain_study import iso
from cohort_study import allocate, baseline
from compare import loadcsv
from equity_study import details
from ladder65_study import choose, index, load_data, stats
from older_study import limits, segments
from probe_study import windows
from proof66_entry import manifest
from proof66_paths import layout
from quota_check import check_state
from quota_stream import reconcile, stream
from rotate_study import parallel
from verify_minute import require, same

ARMS = ("base", "either", "quintile", "shape", "path", "durable", "liquid")


def reference(db, book, seq, s, m, t, arm, base):
    if arm == "liquid":
        block = [p for p in seq if p.end >= t and int(s[p.key]["rank"]) <= 12]
        runs, log = allocate(
            db, book, block, s, t, "main", lambda p: (int(s[p.key]["rank"]), p.key)
        )
    else:
        runs, log = choose(db, book, seq, s, m, t, "main", arm, base)
    return runs, log


def paired(db, book, seq, t, orig, arm):
    keys = orig[14, 0].bids
    part = [p for p in seq if p.key in keys]
    require(len(part) == len(keys))
    state = stream(
        db,
        book,
        part,
        t,
        {c: r.bids for c, r in orig.items()},
        "reserve",
        band=arm != "base",
    )
    check_state(db, book, state)
    result = reconcile(db, book, part, t, state)
    for c, r in result.items():
        old = orig[c]
        require(r.tx.keys() <= old.tx.keys() and r.bids.keys() <= old.bids.keys())
        for k, v in r.tx.items():
            b = old.tx[k]
            p = db.plans[k]
            require(
                v["qty"] <= b["qty"]
                and b["entry_time"] <= v["entry_time"] < p.expiry
                and p.side * (v["entry"] - b["entry"]) <= 0
            )
    return result


def decompose(r, old):
    missing = old.tx.keys() - r.tx.keys()
    saved = -fsum(min(0.0, old.tx[k]["net"]) for k in sorted(missing))
    forgone = fsum(max(0.0, old.tx[k]["net"]) for k in sorted(missing))
    changed = fsum(x["net"] - old.tx[k]["net"] for k, x in r.tx.items())
    same(r.v["net"] - old.v["net"], saved - forgone + changed)
    return {
        "missed": len(missing),
        "saved": saved,
        "forgone": forgone,
        "changed": changed,
    }


def work(root, paths, group, panel):
    scores, projected, fills = paths
    db, folder, seq, s, m = load_data(root, (scores, projected), group, panel)
    verify = {
        index(r): r
        for r in loadcsv(root / "parent65.csv")
        if r["group"] == group and r["panel"] == panel
    }
    require(verify)
    out = defaultdict(list)
    with StudyTape(folder) as tape:
        views = {
            name: (b, v) for name, b, v in layout(db, seq, group, panel, tape, fills)
        }
        _, book = views["now"]
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = bounds[:-1] if panel == "ny" and group != "history" else bounds[:1]
            for i, t in enumerate(starts):
                base = baseline(db, book, seq, s, t)
                for arm in ARMS:
                    orig, _ = reference(db, book, seq, s, m, t, arm, base)
                    tag = {"group": group, "panel": panel, "arm": arm, "pool": pool}
                    for mode, (vdb, vbook) in views.items():
                        runs = (
                            orig
                            if mode == "now"
                            else paired(vdb, vbook, seq, t, orig, arm)
                        )
                        if not i:
                            for k, (stamp, amount, qty) in sorted(
                                orig[14, 0].bids.items()
                            ):
                                edited = runs[14, 0]
                                z = vdb.pending[k]
                                out["reservations"].append(
                                    dict(
                                        **tag,
                                        mode=mode,
                                        key=k,
                                        symbol=db.plans[k].symbol,
                                        stamp=stamp,
                                        old_qty=qty,
                                        qty=edited.bids.get(k, (0, 0, 0))[2],
                                        was=int(k in orig[14, 0].tx),
                                        filled=int(k in edited.tx),
                                        reason=z.reason
                                        if k in edited.bids
                                        else "budget",
                                    )
                                )
                        for c, r in runs.items():
                            fields = dict(**tag, mode=mode, fee=c[0], extra=c[1])
                            before = orig[c]
                            row = dict(
                                **fields,
                                start=iso(t),
                                end=iso(bounds[-1]),
                                **r.v,
                                old=before.v["net"],
                                old_back=before.v["giveback"],
                                old_debit=before.v["debit"],
                                **stats(r, before),
                                **decompose(r, before),
                            )
                            if mode == "now" and arm != "liquid":
                                prev = verify.pop(index(dict(row, mode="main")))
                                for fld in r.v:
                                    same(row[fld], prev[fld])
                            out["accounts"].append(row)
                            if len(starts) > 1:
                                out["restart"].extend(
                                    windows(
                                        r.t,
                                        r.nav,
                                        list(r.tx.values()),
                                        fields,
                                        starts,
                                        i,
                                    )
                                )
                            if i:
                                continue
                            out["trades"].extend(
                                dict(**x, rank=s[x["key"]]["rank"])
                                for x in details(fields, vdb, vbook, r)
                            )
                            month = list(segments(r, fields, bounds))
                            same(fsum(x["net"] for x in month), r.v["net"])
                            out["monthly"].extend(month)
    require(not verify)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def run(root, scores, paths, fills, dest, expected=None):
    manifest()
    parallel(root, (scores, paths, fills), dest, work)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
