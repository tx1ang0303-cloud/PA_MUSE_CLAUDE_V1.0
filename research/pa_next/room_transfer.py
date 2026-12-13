"""Stress-test exactly the same fitted rules on a disjoint panel."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from archive import utc
from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import prepare, read
from opening_study import MONTHS, POOLS
from room_features import FEATURES, extract
from room_forecast import decisions, realized
from room_study import simulate_fold
from verify_minute import require

ORIGINS = [t for t in MONTHS if t >= utc("2025-02-01") // 1000]


def fitted(source):
    rows = loadcsv(source / "evidence.csv")
    for r in rows:
        for f in FEATURES:
            r[f] = float(r[f])
        for f in ("stamp", "n", "rank"):
            r[f] = int(r[f])
    results = {
        r["key"]: {
            "settled": int(r["settled"]),
            "dead": int(r["dead"]),
            "net_r": float(r["net_r"]),
        }
        for r in loadcsv(source / "resolved.csv")
    }
    return rows, results


def transfer(src, source, dest, expected=None):
    import json

    policy = Path(__file__).with_name("room48_transfer.json")
    require(
        hashlib.sha256(policy.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "c7d2c555810e90dada5201b8664e78f2e3989c7272e4f02f7b7dc3d03b928979"
    )
    names = set().union(
        *(
            json.loads(policy.with_name(f + ".json").read_text())
            for f in ("reserved", "confirmation", "replication")
        )
    )
    require(
        len(names) == 107 and names == set(json.loads((src / "specs.json").read_text()))
    )
    dest.mkdir()
    prepare(src, dest)
    db = read(dest)
    training, old = fitted(source)
    require(not names.intersection(r["symbol"] for r in training))
    with StudyTape(src) as tape:
        xs = extract(src, tape, db)
        scores, meta = decisions(xs, old, training=training)
        # Never feed test outcomes to the model.
        y = realized(db, tape)
    export(dest / "evidence.csv", scores)
    export(dest / "snapshots.csv", meta)
    export(dest / "resolved.csv", list(y.values()))
    print(len(scores), "out-of-pool signals", len(y), "triggered", flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [
            pool.submit(simulate_fold, src, dest, p, fee, ORIGINS)
            for fee in (14, 7, 19)
            for p in reversed(POOLS)
        ]
        for job in jobs:
            job.result()
    if expected is not None:
        require(inventory(dest) == inventory(expected))
        print("Transfer matched")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit("room_transfer.py ARCHIVE ORIGINAL_RESULT DEST [EXPECTED]")
    transfer(*map(Path, sys.argv[1:]))
