"""PA66 supplementary study. Independent five-slot reservations, no parent limits."""

import sys
from collections import defaultdict
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from chain_study import iso
from cushion_panel import at
from equity_study import details
from ladder65_study import load_data, stats
from older_study import limits, segments
from probe_study import windows
from proof66_entry import decide, manifest
from proof66_paths import build, layout, lock_log
from quota_check import check_state
from quota_stream import CASES, reconcile, stream
from rotate_study import parallel
from runner_ledger import Valuation
from verify_minute import require, same

VARIANTS = ("now", "paid", "paid_guard", "lag_guard", "turn")


def books(db, seq, group, panel, tape, fills):
    selected = {}
    for name, source, book in layout(db, seq, group, panel, tape, fills):
        if name in VARIANTS:
            selected[name] = (source, book)
        if name in ("paid", "lag"):
            style = "lag_guard" if name == "lag" else "turn"
            bank = {}
            for p in seq:
                if p.key not in book.bank["halves"]:
                    continue
                x = at(tape.prices("range", p.symbol)[0], p.end, p.expiry)
                receipt = decide(
                    p, float(tape.meta[p.symbol]["tickSz"]), name, x, owner="system"
                )
                e = build(
                    p,
                    db.table[p.key],
                    tape,
                    "turn" if name == "paid" else "paid_guard",
                    receipt,
                )
                require(
                    e
                    and e["trial"]
                    == ("proof66_turn" if name == "paid" else "proof66_protect")
                    and not e["missing"]
                    and e["entry_time"] == receipt.hit
                    and e["exit_end"] <= book.bank["halves"][p.key]["exit_end"]
                )
                bank[p.key] = e
            selected[style] = source, Valuation(tape, {"halves": bank})
    require(set(selected) == set(VARIANTS))
    return selected


def batch(db, book, part, t):
    # Synthetic maxima only encode frozen pre-signal market capacity.
    caps = {
        p.key: (
            p.end,
            db.caps[p.key],
            db.caps[p.key] / (float(book.tape.meta[p.symbol]["ctVal"]) * p.entry),
        )
        for p in part
    }
    state = stream(db, book, part, t, dict.fromkeys(CASES, caps), "reserve", band=True)
    check_state(db, book, state)
    admitted = [p for p in part if p.key in state.bids]
    return reconcile(db, book, admitted, t, state), state


def work(root, paths, group, panel):
    if group not in ("history", "aligned", "original") or (
        group == "original" and panel == "ny"
    ):
        return {}
    scores, projected, fills = paths
    db, folder, seq, s, _ = load_data(root, (scores, projected), group, panel)
    out = defaultdict(list)
    with StudyTape(folder) as tape:
        views = books(db, seq, group, panel, tape, fills)
        if panel != "shared":
            for mode in ("turn", "lag_guard"):
                for k, e in views[mode][1].bank["halves"].items():
                    lock_log(
                        out,
                        {
                            "source": "early" if group == "history" else panel,
                            "key": k,
                            "style": mode,
                            "stamp": db.plans[k].end,
                            "symbol": db.plans[k].symbol,
                        },
                        e,
                    )
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = bounds[:-1] if group == "aligned" else bounds[:1]
            for n in (12, 24):
                arm = "main" if n == 12 else "wide"
                for i, t in enumerate(starts):
                    if i and n == 24:
                        break
                    part = [p for p in seq if p.end >= t and int(s[p.key]["rank"]) <= n]
                    for mode in VARIANTS:
                        vdb, vbook = views[mode]
                        runs, state = batch(vdb, vbook, part, t)
                        if mode == "now":
                            orig = runs
                        tag = {
                            "group": group,
                            "panel": panel,
                            "arm": arm,
                            "pool": pool,
                            "mode": mode,
                        }
                        if i == 0:
                            out["pipeline"].extend(
                                dict(
                                    **tag,
                                    **x,
                                    hit=int(x["key"] in state.fills),
                                    pending=vdb.pending[x["key"]].reason,
                                )
                                for x in state.rows
                            )
                        for c, r in runs.items():
                            fields = dict(**tag, fee=c[0], extra=c[1])
                            out["accounts"].append(
                                dict(
                                    **fields,
                                    start=iso(t),
                                    end=iso(bounds[-1]),
                                    **r.v,
                                    **stats(r, orig[c]),
                                    new=len(r.tx.keys() - orig[c].tx.keys()),
                                    removed=len(orig[c].tx.keys() - r.tx.keys()),
                                )
                            )
                            if len(starts) > 1 and n == 12:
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
                            out["trades"].extend(details(fields, vdb, vbook, r))
                            month = list(segments(r, fields, bounds))
                            same(fsum(x["net"] for x in month), r.v["net"])
                            out["monthly"].extend(month)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def run(root, scores, paths, fills, dest, expected=None):
    manifest()
    parallel(root, (scores, paths, fills), dest, work)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
