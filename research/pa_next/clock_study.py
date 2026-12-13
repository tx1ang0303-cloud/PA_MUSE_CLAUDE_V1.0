"""Joint allocation, no clock-specific budgets or synthetic pooling of PnL."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from attempt_run import inventory
from balance_study import StudyTape
from clock_panel import manifest
from compare import loadcsv
from opening_paths import read
from pair_review import idx
from recent_inputs import SHIFT
from room_transfer import ORIGINS
from route_signal import admissions
from step_paths import simulate
from step_study import simulate_accounts
from verify_minute import require, same

POOLS = ("primary", "reserve", "recent")
ARMS = ("ny", "shared", "zero", "seven", "adapted", "extra", "local")


def scenarios():
    for arm in ARMS:
        yield arm, "solo"


def joint(root, folder):
    a, b = read(root / "ny"), read(folder)
    require(a.plans.keys().isdisjoint(b.plans))
    db = SimpleNamespace()
    for key in ("table", "plans", "pending", "series", "caps", "guards"):
        setattr(db, key, getattr(a, key) | getattr(b, key))
    db.plans = dict(sorted(db.plans.items(), key=lambda x: (x[1].end, x[1].symbol)))
    db.events = {name: a.events[name] | b.events[name] for name in ("base", "runner")}
    return db


def features(root, folder):
    local = idx(loadcsv(folder / "local.csv"), "key")
    rows = loadcsv(root / "ny" / "structure.csv")
    for x in rows:
        x.update(window="ny", adapt=x["positive"])
    for x in loadcsv(folder / "structure.csv"):
        start = int(x["stamp"]) % 86400
        require(
            x["market"] == "crypto"
            and (4500 <= start <= 14400 or 29700 <= start <= 39600)
        )
        rows.append(
            dict(
                **x,
                window="zero" if start <= 14400 else "seven",
                adapt=local[x["key"]]["positive"],
            )
        )
    return rows


def choose(rows, pool):
    if pool not in POOLS:
        raise ValueError("unknown pool")
    start = SHIFT if pool == "recent" else ORIGINS[0]
    fixed = admissions(rows, "both", pool, start)["turn_only"]
    local = admissions(
        [dict(x, positive=x["adapt"]) for x in rows], "both", pool, start
    )["turn_only"]
    names = {
        w: {x["key"] for x in rows if x["window"] == w} for w in ("ny", "zero", "seven")
    }
    ny = names["ny"] & fixed
    require(ny == local & names["ny"] and all(r["window"] in names for r in rows))
    return {
        "ny": ny,
        "shared": fixed,
        "zero": ny | (names["zero"] & fixed),
        "seven": ny | (names["seven"] & fixed),
        "adapted": local,
        "extra": fixed - ny,
        "local": local - ny,
    }


def run(root, folder, dest, expected=None):
    manifest()
    dest.mkdir()
    db = joint(root, folder)
    rows = features(root, folder)
    require(idx(rows, "key").keys() == db.plans.keys())
    choices = {pool: choose(rows, pool) for pool in POOLS}
    needed = set().union(*(v for t in choices.values() for v in t.values()))
    entries = {}
    with StudyTape(root) as tape:
        for k, p in db.plans.items():
            if k not in needed or k not in db.events["runner"]:
                continue
            e = simulate(p, db.table[k], tape, "cushion_cost")
            require(e and not e["missing"])
            for field in (
                "entry",
                "entry_time",
                "initial_stop",
                "unit",
                "half",
                "target",
            ):
                same(e[field], db.events["runner"][k][field])
            entries[k] = e
    (dest / "exits.json").write_text(
        json.dumps(
            entries,
            allow_nan=False,
            sort_keys=True,
            default=lambda x: x.item(),
            separators=(",", ":"),
        )
    )
    for pool in POOLS:
        simulate_accounts(
            root,
            db,
            folder,
            {a: entries for a in ARMS},
            "both",
            pool,
            ORIGINS,
            dest / pool,
            controls="ny",
            experiments=scenarios,
            admission=choices[pool],
        )
    print("eligible", len(needed), "triggered", len(entries), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
