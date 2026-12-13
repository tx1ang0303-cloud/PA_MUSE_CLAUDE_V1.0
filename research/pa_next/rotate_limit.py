"""Post-hoc sizing sensitivity. Keep the original primary signal whitelist."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from types import SimpleNamespace

from account import money
from attempt_run import inventory
from balance_study import StudyTape
from basis_study import compare
from chain_study import iso
from compare import export, loadcsv
from equity_check import audit
from equity_study import details
from older_study import limits, segments
from probe_study import windows
from quota_check import check_state
from quota_stream import reconcile, stream
from rotate_stream import manifest, reference, universe
from rotate_stream import run as simulate
from rotate_study import ledger, panel_data, parallel
from verify_minute import require, same

SIZES = (1, 2, 5, 10)


def ask(bids, m, plans, meta):
    if type(m) is not int or m not in SIZES:
        raise ValueError("unknown sizing experiment")
    limits = {}
    for k, (stamp, amount, q) in bids.items():
        p = plans[k]
        size = D(str(q)) * m
        unit = D(meta[p.symbol]["ctVal"]) * money(p.entry) * D("1.001")
        same(amount, unit * D(str(q)))
        if stamp != p.end or size <= 0:
            raise ValueError("invalid primary request")
        limits[k] = (stamp, float(size * unit), float(size))
    return limits


def recalibrate(db, book, seq, scores, t, base, m):
    caps = {c: ask(v.bids, m, db.plans, book.tape.meta) for c, v in base.items()}
    core = [p for p in seq if scores[p.key].rank <= 12]
    s = stream(db, book, core, t, caps)
    check_state(db, book, s)
    main = reconcile(db, book, core, t, s)
    yield "base", main
    # Same dynamic eligibility rules as before, fallback still minimum size only.
    proxy = {c: SimpleNamespace(bids=b) for c, b in caps.items()}
    other, _ = simulate(db, book, seq, scores, t, proxy, "upgrade")
    yield "upgrade", other


def work(root, fit, group, panel):
    db, src = panel_data(root, group, panel)
    primary, plans, scores = universe(db, loadcsv(fit / "calls.csv"), group, panel)
    out = defaultdict(list)
    with StudyTape(src) as tape:
        book = ledger(root, db, tape, group)
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = (
                bounds[:-1] if panel == "ny" and group != "history" else [bounds[0]]
            )
            for i, t in enumerate(starts):
                seq = [p for p in plans if p.end >= t]
                base = reference(db, book, primary, scores, t)
                orig = {
                    "base": base,
                    "upgrade": simulate(db, book, seq, scores, t, base, "upgrade")[0],
                }
                for m in SIZES:
                    for a, runs in recalibrate(db, book, seq, scores, t, base, m):
                        for c, r in runs.items():
                            old = orig[a][c]
                            if m == 1:
                                require(
                                    r.bids == old.bids and r.tx.keys() == old.tx.keys()
                                )
                                for field, v in old.v.items():
                                    same(v, r.v[field])
                            tag = {
                                "group": group,
                                "panel": panel,
                                "pool": pool,
                                "arm": a,
                                "mode": str(m),
                                "fee": c[0],
                                "extra": c[1],
                            }
                            diff = compare(old, r, tag, out["delta"] if not i else None)
                            back = fsum(
                                max(
                                    0.0,
                                    x["giveback"]
                                    - old.tx.get(k, {}).get("giveback", 0.0),
                                )
                                for k, x in r.tx.items()
                            )
                            out["accounts"].append(
                                dict(
                                    **tag,
                                    start=iso(t),
                                    end=iso(bounds[-1]),
                                    **r.v,
                                    **diff,
                                    shift=r.v["net"] - old.v["net"],
                                    more_back=back,
                                )
                            )
                            if len(starts) > 1:
                                out["restart"].extend(
                                    windows(
                                        r.t, r.nav, list(r.tx.values()), tag, starts, i
                                    )
                                )
                            if i:
                                continue
                            out["trades"].extend(details(tag, db, book, r))
                            stages = list(segments(r, tag, bounds))
                            same(fsum(x["net"] for x in stages), r.v["net"])
                            out["monthly"].extend(stages)
    return dict(out)


def run(root, fit, study, dest, expected=None):
    manifest()
    parallel(root, fit, dest, work)

    def link(r):
        return tuple(
            r[f] for f in ("group", "panel", "pool", "arm", "fee", "extra", "start")
        )

    refs = {
        link(r): r
        for r in loadcsv(study / "accounts.csv")
        if r["arm"] in ("base", "upgrade")
    }
    seen = set()
    for r in loadcsv(dest / "accounts.csv"):
        k = link(r)
        require((k, r["mode"]) not in seen and k in refs)
        seen.add((k, r["mode"]))
        same(float(r["net"]) - float(r["shift"]), refs[k]["net"])
        if r["mode"] == "1":
            for f in (
                "net",
                "n",
                "debit",
                "stock",
                "first",
                "second",
                "giveback",
                "dd",
                "slots",
                "orders",
            ):
                same(r[f], refs[k][f])
    require(len(seen) == len(refs) * len(SIZES))
    with (
        StudyTape(root / "early") as early,
        StudyTape(root / "later") as later,
        StudyTape(root / "later" / "fresh") as fresh,
    ):

        def tapes(r):
            return (
                early
                if r["group"] == "history"
                else fresh
                if r["panel"] == "fresh"
                else later
            )

        rows = audit(dest, tapes, {})
        export(dest / "marks.csv", rows)
    print(len(seen), "risk-capped scenarios", len(rows), "minute audits")
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
