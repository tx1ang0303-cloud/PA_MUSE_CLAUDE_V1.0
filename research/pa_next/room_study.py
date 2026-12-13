"""Entry-only overlay for frozen paper plans. No account or broker calls."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from attempt_run import inventory
from compare import loadcsv
from opening_paths import prepare, read
from opening_study import MONTHS, POOLS, simulate
from recent_inputs import SHIFT
from room_features import STYLES, selected
from room_forecast import run
from verify_minute import require


def simulate_fold(src, out, sample, fee, origins=MONTHS):
    evidence = {r["key"]: r for r in loadcsv(out / "evidence.csv")}

    def choose(db, pool, label):
        require(set(evidence) == set(db.plans))
        return [
            p
            for k, p in db.plans.items()
            if p.end >= origins[0]
            and (int(db.table[k]["rank"]) > 12) == (pool == "reserve")
            and (pool != "recent" or p.end >= SHIFT)
            and selected(evidence[k], label)
        ]

    simulate(src, out, sample, fee, variants=STYLES, choose=choose, origins=origins)


def study(src, out, expected=None):
    policy = Path(__file__).with_name("room48_protocol.json")
    require(
        hashlib.sha256(policy.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "67409e3be813686abaed8e833252ee711e90c3fa7118989c710ce13420dc56b6"
    )
    out.mkdir()
    prepare(src, out)
    run(src, read(out), out)
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [
            pool.submit(simulate_fold, src, out, p, b)
            for b in (14, 7, 19)
            for p in reversed(POOLS)
        ]
        for job in jobs:
            job.result()
    if expected is not None:
        require(inventory(out) == inventory(expected))
        print("Identical replay")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("room_study.py SOURCE DEST [EXPECTED]")
    study(*map(Path, sys.argv[1:]))
