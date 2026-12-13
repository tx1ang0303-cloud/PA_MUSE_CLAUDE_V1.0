"""Prepare simulated signal paths separately from account selection."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from balance_study import StudyTape
from compare import export, loadcsv
from exits import grid
from legs_inputs import rates
from liquid_study import limit
from opening_range import scan
from payoff_study import ranking
from recent_inputs import END
from regime_study import replay
from retest_study import reservation
from safety import exposure
from verify_minute import require, same
from window_order import Pending


def outside_collar(p, opening, tick):
    """A trigger may gap beyond its limit. The reservation resolves unfilled."""
    if not np.isfinite([opening, tick]).all() or min(opening, tick) <= 0:
        raise ValueError("invalid trigger quote")
    worst = grid(p.entry * (1 + p.side * 0.0005), tick, -p.side)
    return p.side * (opening - worst) > 0


def prepare(src, out):
    rows, ranked, _ = scan(src)
    prepare_rows(src, out, rows, ranked)


def prepare_rows(src, out, rows, ranked):
    """Use the same entry, pending and exit engine for a different session calendar."""
    export(out / "rank.csv", ranked)
    export(out / "signals.csv", rows)
    state = {}
    with StudyTape(src) as tape:
        for r in rows:
            p = ranking(r, "floor")
            a, f = tape.prices("range", p.symbol)
            i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
            w = a[i:j]
            require(np.array_equal(w[:, 0], np.arange(p.end - 900, p.expiry, 60)))
            if limit(w[:15], p.end) < 90:
                continue
            intent, arm = reservation(p, w, False)
            require(intent.cap >= 90 and arm == p.end)
            node = state[p.key] = {"pending": vars(intent), "events": {}}
            if not intent.hit:
                continue
            touch = w[w[:, 0] == intent.hit]
            require(len(touch) == 1 and touch[0, 5] > 0)
            if outside_collar(p, touch[0, 1], float(tape.meta[p.symbol]["tickSz"])):
                require(intent.release == intent.hit + 60)
                node["rejection"] = "collar"
                continue
            for rule in ("base", "runner"):
                seen = replay(
                    p,
                    r,
                    tape.meta,
                    set(),
                    a,
                    rates(f, p.end),
                    rule="reserve",
                    overlay="staged",
                    not_before=arm,
                    wait_minutes=15,
                    take_bounce=True,
                    trial=None if rule == "base" else "runner",
                )
                require(
                    seen
                    and seen["entry_time"] == intent.hit
                    and not seen["missing"]
                    and seen["exit_end"] <= END
                    and p.side * (seen["stop"] - p.stop) >= 0
                )
                node["events"][rule] = seen
            old, alt = node["events"].values()
            require(alt["exit_end"] <= old["exit_end"])
            for k in ("entry", "initial_stop", "target", "half", "unit"):
                same(old[k], alt[k])
    (out / "paths.json").write_text(
        json.dumps(state, sort_keys=True, default=lambda x: x.item(), allow_nan=False)
    )
    print(
        "prepared",
        len(rows),
        len(state),
        sum(bool(x["events"]) for x in state.values()),
        flush=True,
    )


def read(folder):
    state = json.loads((folder / "paths.json").read_text())
    table = {r["key"]: r for r in loadcsv(folder / "signals.csv") if r["key"] in state}
    plans = {k: ranking(r, "floor") for k, r in table.items()}
    require(set(plans) == set(state))
    pending = {k: Pending(**v["pending"]) for k, v in state.items()}
    return SimpleNamespace(
        plans=plans,
        table=table,
        pending=pending,
        series={k: "range" for k in plans},
        caps={k: x.cap for k, x in pending.items()},
        guards={
            (p.end, *exposure(p.market, p.symbol, p.side)): 2 for p in plans.values()
        },
        events={
            label: {k: v["events"][label] for k, v in state.items() if v["events"]}
            for label in ("base", "runner")
        },
    )


if __name__ == "__main__":
    import sys

    src, dest = map(Path, sys.argv[1:])
    dest.mkdir()
    prepare(src, dest)
