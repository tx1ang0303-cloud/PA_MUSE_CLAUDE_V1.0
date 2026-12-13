"""PA40 account cohorts. The parent PA39 study is unchanged unless optional wave modes are requested."""

import sys
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analog_queue import compare
from analog_study import run_one, stock
from attempt_study import periods, prepare
from balance_study import StudyTape
from compare import export
from path_study import evidence
from session_study import STOCK
from verify_minute import require
from wave_inputs import months

MODES = ("plain", "bounce", "pair", "swing_stop", "adaptive")
RULES = {
    **{m: ("double", m) for m in MODES},
    "decisive": ("decisive", "adaptive"),
    "decisive_base": ("decisive", "bounce"),
    "single": ("single", "adaptive"),
    "single_base": ("single", "bounce"),
    "narrow": ("narrow", "adaptive"),
    "narrow_base": ("narrow", "bounce"),
}
QUEUE = ("bounce", "adaptive", "decisive")


def control(label):
    return {
        "decisive": "decisive_base",
        "single": "single_base",
        "narrow": "narrow_base",
    }.get(label, "bounce")


def decisive(p, w):
    require(
        len(w) == 30 and np.array_equal(w[:, 0], np.arange(p.end - 1800, p.end, 60))
    )
    if min(w[:, 5]) <= 0:
        return False
    d = p.side
    cs = d * D(str(w[-1, 4]))
    v = d * w[:, 2 if d == 1 else 3]
    hi = D(str(max(v[15:])))
    lo = D(str(min(d * w[15:, 3 if d == 1 else 2])))
    return bool(cs > D(str(max(v[:15]))) and 4 * cs >= 3 * hi + lo)


def create(tape, src):
    db = prepare(tape, src, modes=MODES)
    if (src / "ranking.csv").is_file():
        db.bounds = dict(db.bounds, late=(months()[1], db.bounds["late"][1]))
        db.starts = lambda n: months()[1:-1]
    for k, p in db.plans.items():
        r = db.table[k]
        decision = False
        if "double" in r["family"]:
            require(int(r["bar"]) >= 2)
            a, _ = tape.prices(db.series[k], p.symbol)
            stop = a[:, 0].searchsorted(p.end)
            decision = decisive(p, a[stop - 30 : stop])
        r["decisive"] = str(int(decision))
    return db


def select(db, n, label):
    group, m = RULES[label]

    def keep(k):
        if n != "all" and db.series[k] != n:
            return False
        r = db.table[k]
        if not int(r["wide"]) and group != "narrow":
            return False
        target = "single" if group == "single" else "double"
        return target in r["family"].split("+") and (
            group != "decisive" or int(r["decisive"])
        )

    seq = sorted(
        [p for k, p in db.plans.items() if keep(k)], key=lambda p: (p.end, p.symbol)
    )
    require(len(seq) == len({(p.symbol, p.end) for p in seq}))
    return SimpleNamespace(
        seq=seq,
        modes={p.key: m for p in seq},
        pending=db.pending,
        rank=None,
        entries={p.key: db.events[m][p.key] for p in seq if p.key in db.events[m]},
    )


def run(src, root, actions):
    root.mkdir(exist_ok=True)
    samples = periods(src)
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = create(tape, src)
        for task in actions or ("evidence", *samples, *[n + "_queue" for n in samples]):
            if task == "evidence":
                d = root / task
                evidence(tape, db, d, modes=MODES)
                for k, v in [
                    ("plans", list(db.table.values())),
                    ("parents", db.log),
                    ("patterns", db.history),
                ]:
                    export(d / (k + ".csv"), v)
                (d / "specs.json").write_bytes((src / "specs.json").read_bytes())
            elif task in samples:
                run_one(
                    task,
                    tape,
                    db,
                    root,
                    rules=RULES,
                    selector=select,
                    reference=control,
                )
            elif task.endswith("_queue") and task[:-6] in samples:
                compare(task[:-6], tape, db, root / task, rules=QUEUE, selector=select)
            elif task == "stock":
                for n in samples:
                    if n in STOCK:
                        stock(
                            tape,
                            db,
                            root / "evidence",
                            root,
                            rules=RULES,
                            selector=select,
                            modes=MODES,
                            sample=n,
                        )
            else:
                raise ValueError(task)


if __name__ == "__main__":
    a, b, *steps = sys.argv[1:]
    run(Path(a), Path(b), steps)
