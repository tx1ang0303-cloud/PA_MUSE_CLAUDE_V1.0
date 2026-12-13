"""PA64 post-hoc runner test, preserving original orders as hard upper bounds."""

import sys
from collections import defaultdict
from hashlib import sha256
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from chain_study import iso
from cohort_fit import ARMS, manifest
from cohort_guard import TRAILS
from cohort_study import baseline, replay, signals
from compare import loadcsv
from equity_paths import changes
from equity_study import details
from older_study import limits, segments
from probe_study import windows
from quota_check import check_state
from quota_stream import reconcile, stream
from rotate_study import ledger, panel_data, parallel
from runner_ledger import Valuation
from step_paths import simulate
from verify_minute import require, same


def extension():
    manifest()
    supplement = (
        Path(__file__)
        .with_name("cohort64_reversal.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(supplement).hexdigest()
        == "6491cedd2f75fc78c0d5bf5963c329a263d340f2a488972ef085cd04ad3164cf"
    )
    raw = (
        Path(__file__)
        .with_name("cohort64_exits.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "3318fca0938df638f75a985e524fdd90e2e69a01b4f1f243cd42a7cdb888ed96"
    )


def revise(db, book, seq, s, trial, tag, records, *, eligible_keys=None):
    new = {}
    for p in seq:
        k = p.key
        if (
            int(s[k]["rank"]) > 12
            or k not in book.bank["halves"]
            or not (
                any(int(s[k][a]) for a in ARMS)
                if eligible_keys is None
                else k in eligible_keys
            )
        ):
            continue
        e = simulate(p, db.table[k], book.tape, trial)
        ref = book.bank["halves"][k]
        require(
            e
            and not e["missing"]
            and e["trial"] == trial
            and e["exit_end"] <= ref["exit_end"]
        )
        for f in (
            "entry",
            "side",
            "entry_time",
            "first",
            "trim",
            "unit",
            "initial_stop",
            "half",
            "target",
        ):
            same(ref[f], e[f])
        if not e["edits"]:
            for f in ("exit_end", "final_px", "reason", "stop"):
                require(e[f] == ref[f])
        for step in e["edits"]:
            require(
                e["first"] and not e["trim"] and e["first"] < step[0] < e["exit_end"]
            )
            records.append(
                dict(
                    **tag,
                    key=k,
                    mode=trial,
                    symbol=p.symbol,
                    side=p.side,
                    entry=e["entry"],
                    entry_time=e["entry_time"],
                    first=e["first"],
                    half=e["half"],
                    end=e["exit_end"],
                    **dict(
                        zip(
                            (
                                "t",
                                "mark",
                                "anchor",
                                "gross",
                                "turnover",
                                "funding",
                                "reserve",
                                "before",
                                "after",
                            ),
                            step,
                            strict=True,
                        )
                    ),
                )
            )
        new[k] = e
    return Valuation(book.tape, {"halves": new})


def bound(db, book, seq, t, orig, arm):
    keys = orig[14, 0].bids
    part = [p for p in seq if p.key in keys]
    require(len(keys) == len(part))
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
            require(
                v["qty"] <= b["qty"]
                and v["entry_time"] == b["entry_time"]
                and v["exit_end"] <= b["exit_end"]
            )
    return result


def work(root, fit, group, panel):
    db, folder = panel_data(root, group, panel)
    seq, s = signals(db, loadcsv(fit / "calls.csv"), group, panel)
    out = defaultdict(list)
    tag = {"group": group, "panel": panel}
    with StudyTape(folder) as tape:
        book = ledger(root, db, tape, group)
        books = {m: revise(db, book, seq, s, m, tag, out["locks"]) for m in TRAILS}
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = (
                bounds[:-1] if panel == "ny" and group != "history" else [bounds[0]]
            )
            for i, t in enumerate(starts):
                for arm in ("base", *ARMS):
                    orig = (
                        baseline(db, book, seq, s, t)
                        if arm == "base"
                        else replay(db, book, seq, s, t, "main", arm)[0]
                    )
                    for mode, bk in books.items():
                        revised = bound(db, bk, seq, t, orig, arm)
                        for c, r in revised.items():
                            stamp = dict(
                                **tag,
                                pool=pool,
                                mode=mode,
                                arm=arm,
                                fee=c[0],
                                extra=c[1],
                            )
                            old = orig[c]
                            diff = changes(
                                old, r, stamp, out["delta"] if not i else None
                            )
                            out["accounts"].append(
                                dict(
                                    **stamp,
                                    start=iso(t),
                                    end=iso(bounds[-1]),
                                    **r.v,
                                    **diff,
                                    shift=r.v["net"] - old.v["net"],
                                    old=old.v["net"],
                                    old_back=old.v["giveback"],
                                    old_dd=old.v["dd"],
                                )
                            )
                            if len(starts) > 1:
                                out["restart"].extend(
                                    windows(
                                        r.t,
                                        r.nav,
                                        list(r.tx.values()),
                                        stamp,
                                        starts,
                                        i,
                                    )
                                )
                            if i:
                                continue
                            out["trades"].extend(details(stamp, db, bk, r))
                            stages = list(segments(r, stamp, bounds))
                            same(fsum(x["net"] for x in stages), r.v["net"])
                            out["monthly"].extend(stages)
    print(group, panel, len(out["accounts"]), len(out["locks"]), flush=True)
    return dict(out)


def run(root, fit, dest, expected=None):
    extension()
    parallel(root, fit, dest, work)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
