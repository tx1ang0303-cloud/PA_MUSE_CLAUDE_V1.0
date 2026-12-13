"""Frozen entry and exit comparisons over PA54 replays."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import read
from pair_review import idx
from route_signal import BASE, EXIT, NAMES, admissions, extract, manifest, scenarios
from step_paths import choices, panels
from step_study import origin, simulate_accounts
from verify_minute import require


def subset(name):
    return [(scope, pools) for scope, pools in choices(name) if scope.endswith("both")]


def read_paths(root, name):
    path = root / "full" / name / "paths54.json"
    book = json.loads(path.read_text())
    return {arm: book[EXIT.get(arm, BASE)] for arm in NAMES}


def features(prices, src, prior, folder, out):
    out.mkdir()
    db = read(prior)
    flags = idx(loadcsv(folder / "signals52.csv"), "key")
    with np.load(prices / "prefix.npz") as prefix, StudyTape(src) as tape:
        rows = extract(db, src, tape, prefix, flags)
    require(len(rows) == len(db.plans))
    export(out / "structure.csv", rows)


def accounts(name, root, src, prior, folder, out, origins, scope, pool):
    db = read(prior)
    lookup = read_paths(root, name)
    flags = loadcsv(out / "structure.csv")
    starts, _ = origin(scope, pool, origins)
    keys = admissions(flags, scope, pool, starts[0])
    (out / scope).mkdir(exist_ok=True)
    simulate_accounts(
        src,
        db,
        folder,
        lookup,
        scope,
        pool,
        origins,
        out / scope / pool,
        controls=BASE,
        experiments=scenarios,
        admission=keys,
    )


def run(root, prices, dest, expected=None):
    manifest()
    dest.mkdir()
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=5) as pool:
        layout = list(panels(root / "prior" / "inputs", dest, Path(tmp)))
        jobs = [
            pool.submit(features, prices, src, prior, folder, out)
            for name, src, prior, out, origins, folder in layout
        ]
        for job in jobs:
            job.result()
        print("All prefixes reconciled", flush=True)
        jobs = [
            pool.submit(
                accounts, name, root, src, prior, folder, out, origins, scope, sample
            )
            for name, src, prior, out, origins, folder in layout
            for scope, pools in subset(name)
            for sample in pools
        ]
        for job in jobs:
            job.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
