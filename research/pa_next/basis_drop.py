"""Remove opportunities before both accounts. Check time prefixes and the idle slice."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import ALL, VETO, accounts, bound, extension, select, source
from chain_study import iso
from compare import export, loadcsv
from room_transfer import ORIGINS
from runner_ledger import Valuation
from runner_paths import load
from verify_minute import require, same


def removal_sets(db, keys, top):
    yield "all", "", frozenset()
    for k in sorted(keys):
        yield "omit", k, frozenset([k])
    for name in sorted({db.plans[k].symbol for k in keys}):
        yield "symbol", name, frozenset(k for k in keys if db.plans[k].symbol == name)
    for pair in sorted(top):
        yield "pair", "|".join(pair), frozenset(pair)


def winners(r):
    rank = sorted(
        (k for k, x in r.tx.items() if x["net"] > 0), key=lambda k: (-r.tx[k]["net"], k)
    )
    return tuple(sorted(rank[:2]))


def panel(root, paths, fit, study, pool):
    db, folder = source(root, "ny")
    rows = loadcsv(fit / "calls.csv")
    expected = [
        x
        for x in loadcsv(study / "accounts.csv")
        if x["panel"] == "ny" and x["pool"] == pool and x["start"] == iso(ORIGINS[0])
    ]
    tables = defaultdict(list)
    start = ORIGINS[0]
    names = {a: select(rows, "ny", pool, a, start) for a in ALL}
    universe = set.union(*names.values())
    with StudyTape(folder) as tape:
        book = Valuation(tape, load(paths))

        def play(kept):
            all_runs = {}
            cache = {}
            for a in ALL:
                admitted = frozenset(names[a] & kept)
                seq = [p for k, p in db.plans.items() if k in admitted]
                key = a in VETO, admitted
                if key not in cache:
                    if a in VETO:
                        calc = bound(db, book, seq, start, all_runs["legacy"])
                    else:
                        calc = accounts(db, book, seq, start)
                    cache[key] = calc[1]
                all_runs[a] = cache[key]
            return all_runs

        full = play(universe)
        for x in expected:
            control = full[x["arm"]][int(x["fee"]), int(x["extra"])]
            for f in ("n", "orders", "net", "dd", "giveback"):
                same(x[f], control.v[f])
        tops = {a: winners(cur[14, 0]) for a, cur in full.items()}
        cuts = sorted({db.plans[k].end for k in universe})
        for t in cuts[:: max(len(cuts) // 5, 1)]:
            short = play({k for k in universe if db.plans[k].end <= t})
            for a, trials in short.items():
                for case, r in trials.items():
                    require(
                        r.bids
                        == {k: v for k, v in full[a][case].bids.items() if v[0] <= t}
                    )
                    tables["prefix"].append(
                        {
                            "pool": pool,
                            "arm": a,
                            "t": t,
                            "fee": case[0],
                            "extra": case[1],
                            "orders": len(r.bids),
                        }
                    )
        for kind, name, omit in removal_sets(
            db, universe, {t for t in tops.values() if len(t) == 2}
        ):
            current = full if not omit else play(universe - omit)
            for a, trials in current.items():
                for case, r in trials.items():
                    require(omit.isdisjoint(r.bids) and omit.isdisjoint(r.tx))
                    tag = {
                        "pool": pool,
                        "arm": a,
                        "fee": case[0],
                        "extra": case[1],
                        "kind": kind,
                        "name": name,
                    }
                    old = current["legacy"][case]
                    tables["omit"].append(
                        dict(
                            **tag,
                            removed=len(omit),
                            own_top=int(kind == "pair" and frozenset(tops[a]) == omit),
                            **r.v,
                            difference=r.v["net"] - old.v["net"],
                            back_delta=r.v["giveback"] - old.v["giveback"],
                        )
                    )
        if pool == "primary":
            begin, end = ORIGINS[6], ORIGINS[14]
            candidates = {
                r["key"]
                for r in rows
                if r["panel"] == "ny"
                and int(r["rank"]) <= 12
                and int(r["pattern"])
                and begin <= int(r["stamp"]) < end
            }
            require(len(candidates) == 55)
            for variant in ("legacy", "closed", "all_patterns"):
                seq = [
                    p
                    for k, p in db.plans.items()
                    if k in candidates
                    and (variant == "all_patterns" or k in names[variant])
                ]
                _, results = accounts(db, book, seq, begin)
                for (fee, extra), r in results.items():
                    require(all(v["exit_end"] <= end for v in r.tx.values()))
                    same(fsum(x["net"] for x in r.tx.values()), r.v["net"])
                    tables["idle_account"].append(
                        dict(arm=variant, fee=fee, extra=extra, plans=len(seq), **r.v)
                    )
    print(pool, len(universe), len(tables["omit"]), flush=True)
    return dict(tables)


def run(root, paths, fit, study, dest, expected=None):
    extension()
    dest.mkdir()
    tables = defaultdict(list)
    with ProcessPoolExecutor(max_workers=2) as workers:
        jobs = [
            workers.submit(panel, root, paths, fit, study, pool)
            for pool in ("primary", "reserve")
        ]
        for j in jobs:
            for name, rows in j.result().items():
                tables[name].extend(rows)
    for name, z in sorted(tables.items()):
        export(dest / (name + ".csv"), z)
        print(name, len(z))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
