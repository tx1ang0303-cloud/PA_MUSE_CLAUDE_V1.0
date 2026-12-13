"""Offline entry, order-book reference, queue and preflight commands."""

import json
from pathlib import Path

from compare import loadcsv
from entry_queue import paired
from entry_study import simulate
from entry_verify import earlier
from verify_minute import require, same


def depth(root, out):
    # Retain all and only the reference entries. Restore the name of the staged exit.
    records = json.loads((root / "depth.json").read_text())
    prices = {r["key"]: r["entry"] for r in loadcsv(root / "inputs" / "plans.csv")}
    shots = []
    for v in records:
        r = v["row"]
        if r["rule"] != "focus":
            continue
        same(r.pop("signal_trigger"), prices[r["key"]])
        r["rule"] = "staged"
        shots.append(v)
    require(shots)
    with out.open("x") as f:
        json.dump(shots, f, allow_nan=False)
    print("reference legs", len(shots))


def run(src, bank, out, *book):
    require(len(book) <= 1)
    simulate(src, bank, out, depth=book[0] if book else None, impulse=True)


def queue(src, bank, out):
    paired(src, bank, out, impulse=True)


def bank(src, out):
    stats = earlier(src, out)
    print(stats)
    with (out / "audit.json").open("x") as f:
        json.dump(stats, f, indent=1)


if __name__ == "__main__":
    import sys

    {"depth": depth, "run": run, "queue": queue, "bank": bank}[sys.argv[1]](
        *map(Path, sys.argv[2:])
    )
