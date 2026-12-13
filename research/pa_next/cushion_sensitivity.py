"""Drop leading opportunities before selection and allow all released slots to refill."""

import sys
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from cushion_panel import attach, manifest
from cushion_study import TRIAL, readpaths, selected
from fade_leverage import GRID, evaluate
from opening_paths import read
from pair_review import pick
from probe_study import COSTS
from recent_inputs import SHIFT
from room_mixed import combine
from room_transfer import ORIGINS
from step_sensitivity import simulate
from verify_minute import require, same


def run(root, fresh, replay, dest, expected=None):
    manifest()
    dest.mkdir()
    source = root / "prior" / "pa48"
    rows = []
    sizes = []
    positions = []
    for panel in ("combined", "fresh"):
        db = read(source / "combined" if panel == "combined" else fresh)
        directory = replay / panel
        bank = readpaths(directory)
        flags = loadcsv(
            (root / "past" / "combined" if panel == "combined" else fresh)
            / "structure.csv"
        )
        with TemporaryDirectory() as work:
            tmp = Path(work) / "q"
            if panel == "combined":
                tmp.mkdir()
                combine(source / "source", source / "transfer", tmp)
            else:
                attach(root, tmp)
            with StudyTape(tmp) as tape:
                for pool in ("primary", "recent", "reserve"):
                    start = SHIFT if pool == "recent" else ORIGINS[0]
                    saved = loadcsv(directory / "both" / pool / "accounts.csv")
                    keys = selected(flags, "both", pool, start)
                    for fee in COSTS:
                        for arm in TRIAL:
                            tag = {
                                "variant": arm,
                                "fee": fee,
                                "sample": pool,
                                "ledger": "solo",
                            }
                            (row,) = pick(saved, **tag)
                            seq = [p for k, p in db.plans.items() if k in keys[arm]]
                            tx, _, ref = simulate(db, tape, seq, bank[arm], fee, start)
                            for f in ("n", "net", "orders", "dd_cash", "giveback"):
                                same(ref[f], row[f])
                            if arm == "cushion_cost" and tx:
                                trades = pick(
                                    loadcsv(directory / "both" / pool / "trades.csv"),
                                    **tag,
                                )
                                require({x["key"] for x in trades} == tx.keys())
                                for anchor in (0, 1, 20):
                                    for lev in GRID:
                                        if lev < anchor:
                                            continue
                                        hdr = dict(
                                            **tag, panel=panel, anchor=anchor, lever=lev
                                        )
                                        result, info = evaluate(
                                            db,
                                            tape,
                                            bank[arm],
                                            trades,
                                            fee,
                                            start,
                                            lev,
                                            anchor,
                                        )
                                        if anchor in (0, 1, lev):
                                            factor = lev if anchor == 1 else 1
                                            for label, key in (
                                                ("net", "net"),
                                                ("draw", "dd_cash"),
                                                ("worst", "worst"),
                                                ("giveback", "giveback"),
                                                ("stressed", "extra_stop"),
                                            ):
                                                same(
                                                    result[label],
                                                    float(row[key]) * factor,
                                                )
                                        sizes.append(dict(**hdr, **result))
                                        positions.extend(dict(**hdr, **z) for z in info)
                            ranked = sorted(tx, key=tx.get, reverse=True)
                            for cutoff in (1, 2):
                                if len(ranked) < cutoff:
                                    continue
                                skip = ranked[:cutoff]
                                new, _, money = simulate(
                                    db,
                                    tape,
                                    [p for p in seq if p.key not in skip],
                                    bank[arm],
                                    fee,
                                    start,
                                )
                                require(set(skip).isdisjoint(new))
                                fixed = fsum(x for k, x in tx.items() if k not in skip)
                                if cutoff == 1:
                                    same(fixed, row["excluding_best"])
                                rows.append(
                                    dict(
                                        **tag,
                                        panel=panel,
                                        omit=cutoff,
                                        removed=" ".join(skip),
                                        remaining=len(tx) - cutoff,
                                        old=ref["net"],
                                        fixed=fixed,
                                        added=len(set(new) - set(tx)),
                                        **money,
                                    )
                                )
    export(dest / "omissions.csv", rows)
    export(dest / "sizes.csv", sizes)
    export(dest / "positions.csv", positions)
    print(len(rows), len(sizes), len(positions), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
