"""Frozen opportunity selection and cost/confirmation exits in a single five-slot simulation."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from compare import loadcsv
from cushion_guard import POLICIES
from cushion_panel import attach, manifest
from opening_paths import read
from room_transfer import ORIGINS
from route_signal import admissions
from route_study import subset
from step_paths import panels, simulate
from step_study import origin, simulate_accounts
from verify_minute import require, same

BASE = "turn_mid"
TRIAL = {
    BASE: "fade_mid",
    "turn_mix": "fade_mix",
    "turn_safe": "fade_safe",
    "turn_only": "step_follow",
    "step_follow": "step_follow",
    **{x: x for x in POLICIES},
}


def scenarios():
    yield BASE, "solo"
    for arm in TRIAL:
        if arm != BASE:
            yield arm, "solo"
            yield arm, "bounded"


def material(root, fresh, dest, temp):
    for name, src, prior, out, origins, flags in panels(root / "prior", dest, temp):
        yield name, src, prior, out, origins, flags, root / "past" / name
    extra = temp / "additional"
    attach(root, extra)
    yield "fresh", extra, fresh, dest / "fresh", ORIGINS, fresh, fresh


def groups(name):
    return subset("combined" if name == "fresh" else name)


def selected(rows, scope, pool, start):
    old = admissions(rows, scope, pool, start)
    return {
        arm: old["step_follow" if arm == "step_follow" else "turn_only"]
        for arm in TRIAL
    }


def readpaths(out):
    bank = json.loads((out / "paths56.json").read_text())
    return {arm: bank[trial] for arm, trial in TRIAL.items()}


def paths(src, prior, out, features):
    out.mkdir()
    db = read(prior)
    pool = loadcsv(features / "structure.csv")
    require({x["key"] for x in pool} == db.plans.keys())
    eligible = set.union(
        *(
            admissions(pool, "raw_both", bucket, 0)["turn_only"]
            for bucket in ("primary", "reserve")
        )
    )
    bank = {trial: {} for trial in TRIAL.values()}
    with StudyTape(src) as tape:
        for k, b in db.events["runner"].items():
            if k not in eligible:
                continue
            p = db.plans[k]
            for label, paths_for_trial in bank.items():
                e = simulate(p, db.table[k], tape, label)
                require(e and not e["missing"])
                for f in (
                    "entry",
                    "entry_time",
                    "initial_stop",
                    "unit",
                    "half",
                    "target",
                ):
                    same(e[f], b[f])
                if label in POLICIES:
                    ref = bank["fade_mid"][k]
                    require(
                        e["exit_end"] <= ref["exit_end"]
                        and e["first"] in (0, ref["first"])
                        and e["trim"] in (0, ref["trim"])
                    )
                paths_for_trial[k] = e
    require(
        all(
            paths.keys() == eligible & db.events["runner"].keys()
            for paths in bank.values()
        )
    )
    (out / "paths56.json").write_text(
        json.dumps(
            bank,
            sort_keys=True,
            allow_nan=False,
            default=lambda x: x.item(),
            separators=(",", ":"),
        )
    )
    print(out, len(eligible), len(bank["fade_mid"]), flush=True)


def batch(src, prior, out, origins, flags, features, scope, pool):
    frame = loadcsv(features / "structure.csv")
    starts, _ = origin(scope, pool, origins)
    selection = selected(frame, scope, pool, starts[0])
    db = read(prior)
    bank = readpaths(out)
    require(
        all(selection[k] & db.events["runner"].keys() <= bank[k].keys() for k in TRIAL)
    )
    (out / scope).mkdir(exist_ok=True)
    simulate_accounts(
        src,
        db,
        flags,
        bank,
        scope,
        pool,
        origins,
        out / scope / pool,
        controls=BASE,
        experiments=scenarios,
        admission=selection,
    )


def run(root, fresh, dest, expected=None):
    manifest()
    dest.mkdir()
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=5) as workers:
        layout = list(material(root, fresh, dest, Path(tmp)))
        jobs = [
            workers.submit(paths, src, prior, out, features)
            for _, src, prior, out, _, _, features in layout
        ]
        for job in jobs:
            job.result()
        tasks = [
            (src, prior, out, origins, flags, features, scope, pool)
            for name, src, prior, out, origins, flags, features in layout
            for scope, pools in groups(name)
            for pool in pools
        ]
        tasks.sort(key=lambda x: (not x[-2].startswith("raw"), x[-1] == "recent"))
        jobs = [workers.submit(batch, *x) for x in tasks]
        for job in jobs:
            job.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
