"""Freeze all eligible paths, including those later discarded for lack of budget."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from legs_inputs import rates
from opening_paths import read
from opening_study import POOLS
from probe_archive import BOUND
from probe_signal import protocol
from regime_study import replay
from slice_study import inputs
from step_guard import STEPS
from verify_minute import require, same


def frozen():
    protocol()
    extension = (
        Path(__file__)
        .with_name("step53_extension.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(extension).hexdigest()
        == "d3b9acba1dcddc804bde8fbd0d0163fac4305e9a821418c876e1c4068539679b"
    )
    raw = (
        Path(__file__)
        .with_name("step53_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "c82a01ed99763e7c89741631d1e83b0a5b4bee6c739627fb3a2a09e828e91b2d"
    )


def panels(root, dest, scratch):
    for name, src, prior, out, origins in inputs(root / "pa48", dest, scratch):
        yield name, src, prior, out, origins, root / "first" / name
    yield (
        "early",
        root / "history",
        root / "old" / "early" / "prior",
        dest / "early",
        BOUND,
        root / "old" / "early",
    )


def choices(name):
    if name == "early":
        yield "early", POOLS[:2]
        yield "early_both", POOLS[:2]
    else:
        yield "selected", POOLS
        yield "both", POOLS
        if name == "combined":
            yield "raw", POOLS
            yield "raw_both", POOLS


def simulate(p, row, tape, trial):
    a, f = tape.prices("range", p.symbol)
    return replay(
        p,
        row,
        tape.meta,
        set(),
        a,
        rates(f, p.end),
        rule="reserve",
        overlay="staged",
        not_before=p.end,
        wait_minutes=15,
        take_bounce=True,
        trial=trial,
    )


def paths(name, src, prior, out):
    out.mkdir()
    db = read(prior)
    bank = {arm: {} for arm in STEPS}
    with StudyTape(src) as tape:
        for k, base in db.events["runner"].items():
            p = db.plans[k]
            require(simulate(p, db.table[k], tape, "runner") == base)
            for arm in STEPS:
                z = simulate(p, db.table[k], tape, arm)
                require(z and not z["missing"] and z["exit_end"] <= base["exit_end"])
                for fld in (
                    "entry_time",
                    "entry",
                    "initial_stop",
                    "unit",
                    "half",
                    "target",
                ):
                    same(z[fld], base[fld])
                bank[arm][k] = z
    (out / "paths53.json").write_text(
        json.dumps(
            bank,
            sort_keys=True,
            allow_nan=False,
            default=lambda x: x.item(),
            separators=(",", ":"),
        )
    )
    print(name, len(bank[STEPS[0]]), flush=True)


def run(root, dest, expected=None):
    frozen()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as folder,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        tasks = [
            pool.submit(paths, n, s, p, o)
            for n, s, p, o, _, _ in panels(root, dest, Path(folder))
        ]
        for t in tasks:
            t.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
