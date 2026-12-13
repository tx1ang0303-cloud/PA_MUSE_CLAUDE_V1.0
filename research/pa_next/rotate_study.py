"""PA63, price an affordable alternative with primary orders on the same cash ledger."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import compare, source
from chain_study import iso
from compare import export, loadcsv
from equity_study import JOBS, details
from older_fit import halves
from older_study import limits, segments
from opening_paths import read
from probe_study import windows
from rotate_stream import MODES, manifest, reference, universe
from rotate_stream import run as simulate
from runner_ledger import Valuation
from runner_paths import load
from verify_minute import require, same


def panel_data(root, group, panel):
    if group == "history":
        return read(root / "earlypath"), root / "early"
    return source(root / "later", panel)


def ledger(root, db, tape, group):
    return Valuation(
        tape,
        {"halves": halves(db, tape)} if group == "history" else load(root / "bank"),
    )


def control(root, group, panel):
    z = {}
    for r in loadcsv(root / "bounded.csv"):
        if r["panel"] == panel and r["group"] == group and r["pool"] != "reserve":
            k = (r["pool"], r["start"], int(r["fee"]), int(r["extra"]))
            require(k not in z and r["arm"] == "bounded")
            z[k] = r
    return z


def work(root, fit, group, panel):
    db, src = panel_data(root, group, panel)
    flags = loadcsv(fit / "calls.csv")
    primary, all_plans, scores = universe(db, flags, group, panel)
    out = defaultdict(list)
    verify = control(root, group, panel)
    with StudyTape(src) as tape:
        book = ledger(root, db, tape, group)
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = (
                bounds[:-1] if panel == "ny" and group != "history" else [bounds[0]]
            )
            for i, t in enumerate(starts):
                seq = [p for p in all_plans if p.end >= t]
                base = reference(db, book, primary, scores, t)
                for c, r in base.items():
                    saved = verify.pop((pool, iso(t), *c))
                    for f, v in r.v.items():
                        same(saved[f], v)
                for mode in MODES:
                    runs, log = simulate(db, book, seq, scores, t, base, mode)
                    tag = {"group": group, "panel": panel, "pool": pool, "arm": mode}
                    if not i:
                        out["trace"].extend(
                            dict(**tag, **z, entered=int(z["key"] in runs[14, 0].tx))
                            for z in log
                        )
                    for c, r in runs.items():
                        fields = dict(**tag, fee=c[0], extra=c[1])
                        v = base[c]
                        aside = {k: x for k, x in r.tx.items() if scores[k].rank > 12}
                        delta = compare(v, r, fields, out["delta"] if not i else None)
                        require(delta["added"] == len(aside))
                        for k, x in r.tx.items():
                            if k in v.tx:
                                require(x["qty"] <= v.tx[k]["qty"])
                        extra_back = fsum(
                            max(
                                0.0,
                                x["giveback"] - v.tx.get(k, {}).get("giveback", 0.0),
                            )
                            for k, x in r.tx.items()
                        )
                        side_net = fsum(x["net"] for x in aside.values())
                        same(side_net, delta["added_net"])
                        out["accounts"].append(
                            dict(
                                **fields,
                                start=iso(t),
                                end=iso(bounds[-1]),
                                **r.v,
                                **delta,
                                more_back=extra_back,
                                shift=r.v["net"] - v.v["net"],
                                main_shift=r.v["net"] - side_net - v.v["net"],
                                fallback_orders=sum(
                                    scores[k].rank > 12 for k in r.bids
                                ),
                            )
                        )
                        if len(starts) > 1:
                            out["restart"].extend(
                                windows(
                                    r.t, r.nav, list(r.tx.values()), fields, starts, i
                                )
                            )
                        if i:
                            continue
                        out["trades"].extend(
                            dict(**x, rank=scores[x["key"]].rank)
                            for x in details(fields, db, book, r)
                        )
                        stages = list(segments(r, fields, bounds))
                        same(fsum(x["net"] for x in stages), r.v["net"])
                        out["monthly"].extend(stages)
    require(not verify)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def parallel(root, fit, dest, worker):
    out = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        pending = [pool.submit(worker, root, fit, *job) for job in JOBS]
        for p in pending:
            for name, rows in p.result().items():
                out[name].extend(rows)
    dest.mkdir()
    for name, z in sorted(out.items()):
        export(dest / (name + ".csv"), z)


def run(root, fit, dest, expected=None):
    manifest()
    parallel(root, fit, dest, work)
    if expected:
        require(inventory(expected) == inventory(dest))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
