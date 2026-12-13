"""Drop leading opportunities before selection and allow all released slots to refill."""

import sys
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import read
from pair_review import pick
from probe_study import COSTS
from recent_inputs import SHIFT
from room_mixed import combine
from room_transfer import ORIGINS
from route_signal import NAMES, admissions, manifest
from route_study import read_paths
from step_sensitivity import simulate
from verify_minute import require, same


def run(root, replay, dest, expected=None):
    manifest()
    dest.mkdir()
    source = root / "prior" / "inputs" / "pa48"
    db = read(source / "combined")
    bank = read_paths(root, "combined")
    directory = replay / "combined"
    flags = loadcsv(directory / "structure.csv")
    rows = []
    with TemporaryDirectory() as work:
        combine(source / "source", source / "transfer", Path(work))
        with StudyTape(Path(work)) as tape:
            for pool in ("primary", "recent", "reserve"):
                start = SHIFT if pool == "recent" else ORIGINS[0]
                saved = loadcsv(directory / "both" / pool / "accounts.csv")
                keys = admissions(flags, "both", pool, start)
                for fee in COSTS:
                    for arm in NAMES:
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
    print(len(rows), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
