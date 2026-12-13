"""PA41. Group and continuous start dates share the same pass criteria."""

import json
import sys
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

from attempt_pool import Union, join
from balance_study import StudyTape
from compare import loadcsv
from level_study import (
    MODES,
    QUEUE,
    RULES,
    books,
    control,
    create,
    orderbook,
    select,
    simulate,
)
from path_verify import accounts
from session_queue import joint
from verify_minute import require
from wave_pool import calendar


def audit(root, tape, db, out, names):
    pricing = books(names)
    if pricing:
        joint(
            root / "evidence",
            tape,
            db,
            out,
            modes=MODES,
            rules=QUEUE,
            selector=select,
            samples=tuple(pricing),
        )
    accounts(
        tape,
        db,
        root,
        out,
        periods=names,
        books=pricing,
        queues=QUEUE,
        rules=RULES,
        baseline=control,
        select=select,
        starts=db.starts,
    )


def continuous(tape, db, groups, root, cap):
    db.starts = calendar
    db.rank_cap = cap
    db.rollover = True
    d = root / "evidence"
    d.mkdir(parents=True)
    all_rows = []
    for x in groups:
        rows = json.loads((x / "evidence/depth.json").read_text())
        all_rows.extend(rows)
    (d / "depth.json").write_text(json.dumps(all_rows, allow_nan=False))
    simulate(tape, db, root, "all")
    orderbook(tape, db, root, "all")
    out = root / "audit"
    out.mkdir()
    audit(root, tape, db, out, ("all",))


def benchmark(root, baseline):
    for g, count in [("core", 60), ("expanded", 68)]:
        for m in ("plain", "bounce"):
            name = m + "_14_trades.csv"
            original = loadcsv(baseline / (g + "_" + name))
            if m == "plain":
                require(len(original) == count)
            require(original == loadcsv(root / g / "all" / name))


def run(data, ref, dest):
    with ExitStack() as stack:

        def source(name):
            src = data / name
            tape = stack.enter_context(StudyTape(src))
            tape.prices = lru_cache(None)(tape._fetch)
            return tape, create(tape, src)

        a, x = source("inputs")
        b, y = source("extra")
        groups = [ref / "original", ref / "additional"]
        u = Union(a, b)
        core = join(x, y)
        continuous(u, core, groups, dest / "core", 20)
        c, z = source("broad")
        groups.append(ref / "rolling")
        joined = join(core, z)
        tape = Union(u, c)
        continuous(tape, joined, groups, dest / "expanded", 20)
        benchmark(dest, data / "pa40")
        continuous(tape, joined, groups, dest / "full", 40)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
