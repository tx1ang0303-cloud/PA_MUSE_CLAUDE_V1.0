"""Shared ordered cash vs PA59 blanket minima, in independent paper accounts."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import PANELS, bound, compare, select, source
from chain_study import iso
from clock_study import POOLS
from compare import export, loadcsv
from probe_study import windows
from quota_stream import ARMS, manifest, reconcile, stream
from room_transfer import ORIGINS
from runner_ledger import Valuation, agree, cycle
from runner_paths import load
from step_study import origin
from verify_minute import require, same


def inputs(db, flags, panel, pool, t):
    keys = select(flags, panel, pool, "legacy", t)
    keep = select(flags, panel, pool, "closed_veto", t)
    require(keep <= keys <= db.plans.keys())
    return [p for k, p in db.plans.items() if k in keys], keep


def requests(runs):
    return {k: r.bids for k, r in runs.items()}


def trial(db, book, seq, keep, start, arms=ARMS):
    require(set(arms) <= set(ARMS))
    veto = [p for p in seq if p.key in keep]
    caps = requests(cycle(db, book, seq, "halves", start, "original"))
    raw = cycle(db, book, seq, "halves", start, "first_gain", caps)
    legacy = agree(db, book, seq, "halves", start, "first_gain", raw)
    prior = bound(db, book, veto, start, legacy)[1]
    before = requests(prior)
    shadow = stream(db, book, seq, start, caps)
    common = dict.fromkeys(caps, shadow.bids)
    yield "legacy", legacy, None
    yield "prior", prior, None
    if "stream" in arms:
        yield "shared_cash", reconcile(db, book, seq, start, shadow), shadow
    guarded = stream(db, book, seq, start, caps, band=True)
    if "band_stream" in arms:
        yield "band_shadow", reconcile(db, book, seq, start, guarded), guarded
    for name, limits, kind in (
        ("stream", common, "full"),
        ("direct", caps, "full"),
        ("reserve", caps, "reserve"),
        ("bounded", before, "reserve"),
        ("minimum", before, "minimum"),
        ("band", before, "full"),
        ("band_half", before, "reserve"),
        ("band_open", caps, "reserve"),
        ("band_stream", dict.fromkeys(caps, guarded.bids), "full"),
    ):
        if name not in arms:
            continue
        state = stream(
            db, book, veto, start, limits, kind, band=name.startswith("band")
        )
        replay = reconcile(db, book, veto, start, state)
        if name in ("bounded", "minimum", "band", "band_half"):
            for case, r in replay.items():
                base = prior[case]
                require(
                    r.bids.keys() <= base.bids.keys() and r.tx.keys() <= base.tx.keys()
                )
                for k, x in r.tx.items():
                    require(
                        x["qty"] <= base.tx[k]["qty"]
                        and x["net"] >= min(0.0, base.tx[k]["net"]) - 1e-8
                        and x["giveback"] <= base.tx[k]["giveback"] + 1e-8
                    )
        yield name, replay, state


def expected(study, panel):
    result = {}
    for row in loadcsv(study / "accounts.csv"):
        if row["arm"] in ("legacy", "closed_veto") and row["panel"] == panel:
            k = (
                row["pool"],
                row["arm"],
                row["start"],
                int(row["fee"]),
                int(row["extra"]),
            )
            require(k not in result)
            result[k] = row
    return result


def work(root, path, fit, study, panel):
    db, folder = source(root, panel)
    flags = loadcsv(fit / "calls.csv")
    saved = expected(study, panel)
    tables = defaultdict(list)
    with StudyTape(folder) as tape:
        book = Valuation(tape, load(path))
        for pool in POOLS:
            starts, _ = origin("both", pool, ORIGINS)
            for i, t in enumerate(starts):
                seq, keep = inputs(db, flags, panel, pool, t)
                old = {}
                for arm, results, state in trial(db, book, seq, keep, t):
                    if state is None:
                        old[arm] = results
                    ref = old[
                        "legacy"
                        if arm in ("legacy", "shared_cash", "band_shadow")
                        else "prior"
                    ]
                    tag = {"panel": panel, "pool": pool, "arm": arm}
                    if not i and state is not None:
                        for x in state.rows:
                            base = ref[14, 0]
                            k = x["key"]
                            tables["trace"].append(
                                dict(
                                    **tag,
                                    **x,
                                    before=base.bids.get(k, (0, 0, 0))[2],
                                    fill=int(k in state.fills),
                                )
                            )
                    for case, r in results.items():
                        fee, extra = case
                        fields = dict(**tag, fee=fee, extra=extra)
                        delta = compare(
                            ref[case], r, fields, tables["trades"] if not i else None
                        )
                        if state is None:
                            record = saved.pop(
                                (
                                    pool,
                                    "closed_veto" if arm == "prior" else arm,
                                    iso(t),
                                    fee,
                                    extra,
                                )
                            )
                            for f, v in r.v.items():
                                same(record[f], v)
                        oldb = ref[case].bids
                        orders = sum(k not in oldb for k in r.bids)
                        raised = sum(
                            r.bids[k][2] > oldb[k][2] for k in r.bids if k in oldb
                        )
                        tables["accounts"].append(
                            dict(
                                **fields,
                                start=iso(t),
                                **r.v,
                                **delta,
                                enabled=orders,
                                raised=raised,
                            )
                        )
                        if pool != "recent":
                            tables["windows"].extend(
                                windows(
                                    r.t, r.nav, list(r.tx.values()), fields, ORIGINS, i
                                )
                            )
                            if not i and case == (14, 0):
                                for a, b in pairwise(ORIGINS):
                                    tables["monthly"].append(
                                        dict(
                                            **tag,
                                            start=iso(a),
                                            n=sum(
                                                a <= x["entry_time"] < b
                                                for x in r.tx.values()
                                            ),
                                            net=float(
                                                r.nav[r.t <= b][-1]
                                                - r.nav[r.t <= a][-1]
                                            ),
                                        )
                                    )
        if panel == "ny":
            start, end = ORIGINS[6], ORIGINS[14]
            keys = {
                x["key"]
                for x in flags
                if x["panel"] == panel
                and int(x["rank"]) <= 12
                and int(x["pattern"])
                and start <= int(x["stamp"]) < end
            }
            seq = [p for k, p in db.plans.items() if k in keys]
            require(len(seq) == 55)
            for arm, results, state in trial(db, book, seq, keys, start):
                if state is not None:
                    for x in state.rows:
                        tables["idle_trace"].append(dict(arm=arm, **x))
                for case, r in results.items():
                    require(all(v["exit_end"] <= end for v in r.tx.values()))
                    tables["idle"].append(
                        dict(arm=arm, fee=case[0], extra=case[1], **r.v)
                    )
    require(not saved)
    print(panel, len(tables["accounts"]), flush=True)
    return dict(tables)


def run(root, path, fit, study, dest, expected_tree=None):
    manifest()
    dest.mkdir()
    tables = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(work, root, path, fit, study, panel) for panel in PANELS]
        for job in jobs:
            for name, z in job.result().items():
                tables[name].extend(z)
    for name, z in sorted(tables.items()):
        export(dest / (name + ".csv"), z)
        print(name, len(z))
    if expected_tree:
        require(inventory(dest) == inventory(expected_tree))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
