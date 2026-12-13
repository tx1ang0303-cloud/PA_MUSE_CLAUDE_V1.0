"""PA54. All frozen panels, priorities, clocks, lots and exit alternatives."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from fade_guard import ARMS
from opening_paths import read
from step_paths import choices, frozen, panels, simulate
from step_study import simulate_accounts
from verify_minute import require, same

BASE = "step_follow"


def manifest():
    frozen()
    extra = (
        Path(__file__)
        .with_name("fade54_addendum.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(extra).hexdigest()
        == "c7afe6f2d1cf9e7af0a9b0e2ada135413739164f23102deaf95a71d3dafadc70"
    )
    raw = (
        Path(__file__)
        .with_name("fade54_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "17d44b649c28be046464f497e998d89d459bf0147ed9a9f5b1ee95700dbe7539"
    )


def scenarios():
    yield BASE, "solo"
    for arm in ARMS:
        for ledger in ("solo", "bounded"):
            yield arm, ledger


def freeze_paths(name, src, prior, reference, out):
    out.mkdir()
    db = read(prior)
    old = json.loads((reference / "paths53.json").read_text())[BASE]
    require(old.keys() == db.events["runner"].keys())
    maps = {BASE: old, **{arm: {} for arm in ARMS}}
    with StudyTape(src) as tape:
        for k, b in old.items():
            p = db.plans[k]
            require(simulate(p, db.table[k], tape, BASE) == b)
            for arm in ARMS:
                e = simulate(p, db.table[k], tape, arm)
                require(e and not e["missing"] and e["exit_end"] <= b["exit_end"])
                for f in (
                    "entry_time",
                    "entry",
                    "initial_stop",
                    "unit",
                    "half",
                    "target",
                ):
                    same(e[f], b[f])
                maps[arm][k] = e
    (out / "paths54.json").write_text(
        json.dumps(
            maps,
            sort_keys=True,
            allow_nan=False,
            default=lambda x: x.item(),
            separators=(",", ":"),
        )
    )
    print(name, len(old), flush=True)


def batch(src, prior, folder, root, scope, pool, origins):
    bank = json.loads((root / "paths54.json").read_text())
    simulate_accounts(
        src,
        read(prior),
        folder,
        bank,
        scope,
        pool,
        origins,
        root / scope / pool,
        controls=BASE,
        experiments=scenarios,
    )


def run(root, dest, expected=None):
    manifest()
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as tmp, ProcessPoolExecutor(max_workers=5) as w:
        groups = list(panels(root / "inputs", dest, Path(tmp)))
        builds = [
            w.submit(freeze_paths, n, s, p, root / "sweep" / n, o)
            for n, s, p, o, _, _ in groups
        ]
        for f in builds:
            f.result()
        jobs = []
        for name, src, prior, out, origins, folder in groups:
            for scope, pools in choices(name):
                (out / scope).mkdir()
                for pool in pools:
                    jobs.append(
                        w.submit(batch, src, prior, folder, out, scope, pool, origins)
                    )
        for job in jobs:
            job.result()
    if expected:
        require(inventory(dest) == inventory(expected))
        print("Replay identical")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
