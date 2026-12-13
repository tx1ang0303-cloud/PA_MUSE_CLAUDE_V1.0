"""Combine previously frozen setups with newly screened signal bars, without reading private data."""

from contextlib import contextmanager
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from protect_study import original, source
from recent_extend import unique
from session_study import build
from signal_shape import check, screen
from verify_minute import require

VARIANTS = (
    "reference",
    "direct",
    "stock_plus",
    "blend",
    "reserve_reference",
    "reserve_blend",
    "child",
    "child_limited",
)


def supplement(tape, path):
    prior = tape.prices
    extra = {}
    for s in ("RAY", "LIT"):
        prices, f = prior("late", s)
        chunks = [
            np.load(n, allow_pickle=False) for n in sorted(path.glob(s + "_60_*.npy"))
        ]
        (rate,) = [np.load(n, allow_pickle=False) for n in path.glob(s + "_0_*.npy")]
        require(
            len(chunks) == 15
            and np.isfinite(rate).all()
            and max(np.diff(rate[:, 0])) <= 28800
        )
        for block in chunks:
            require(np.isfinite(block).all() and np.all(np.diff(block[:, 0]) == 60))
        joint = unique([prices, *chunks])
        # The first recovered minute intentionally overlaps the old snapshot.
        require(sum(map(len, chunks)) + len(prices) > len(joint))
        extra[s] = (joint, unique([f, rate]))

    def read(n, s):
        if n == "late" and s in extra:
            return extra[s]
        return prior(n, s)

    tape.prices = lru_cache(None)(read)


def choose(rows, signals, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown paper test")
    mode = variant.removeprefix("reserve_")
    if mode == "reference":
        return list(rows), []
    if mode == "direct":
        return [], list(signals)
    if mode in ("child", "child_limited"):
        return [r for r in rows if r["reversal"] == "eligible"], []

    # Compare the simultaneous contenders first. A direct signal suppressed
    # by an earlier parent's rejection is not counted as a prior opening.
    def time(x):
        return int(x["end"]), x["symbol"]

    by_time = {}
    used = set()
    for priority, group in enumerate((rows, signals)):
        for r in group:
            if priority and mode == "stock_plus" and r["market"] != "stock":
                continue
            require(int(r["parent_time"]) <= int(r["end"]))
            by_time.setdefault(time(r), []).append((priority, r))
    chosen = ([], [])
    for k in sorted(by_time):
        for tag, row in by_time[k]:
            if row["parent"] not in used:
                used.add(row["parent"])
                chosen[tag].append(row)
                break
    return chosen


def reversal(p, prices):
    i = prices[:, 0].searchsorted(p.end)
    w = prices[i - 30 : i]
    require(
        len(w) == 30 and np.array_equal(w[:, 0], np.arange(p.end - 1800, p.end, 60))
    )
    if min(w[:, 5]) <= 0:
        return "inactive"

    def fold(a):
        t = int(a[-1, 0]) + 60
        return np.array(
            [
                t,
                a[0, 1],
                max(a[:, 2]),
                min(a[:, 3]),
                a[-1, 4],
                sum(a[:, 5]),
                t // 900,
                0.0,
            ]
        )

    return check(p, "fade", fold(w[:15]), fold(w[15:]), w[15:], owner="system")


def scoped(db, mode):
    a, b = choose(db.reversals, db.signals, mode)
    ids = [r["key"] for r in a + b]
    keys = set(ids)
    require(len(keys) == len(ids))
    seq = sorted([db.plans[k] for k in keys], key=lambda p: (p.end, p.symbol))
    require(len(seq) == len({(p.end, p.symbol) for p in seq}))
    require(len(seq) == len({db.table[k]["parent"] for k in keys}))
    return SimpleNamespace(
        seq=seq,
        modes={p.key: "bounce" for p in seq},
        pending=db.pending,
        rank=None,
        entries={
            p.key: db.events["bounce"][p.key]
            for p in seq
            if p.key in db.events["bounce"]
        },
    )


@contextmanager
def collection(folder, sample):
    with source(folder, sample) as (tape, db, bounds, starts):
        ref = original(db, sample, "bounce")
        db.reversals = [db.table[p.key] for p in ref.seq]
        for p in ref.seq:
            db.table[p.key]["reversal"] = reversal(
                p, tape.prices(db.series[p.key], p.symbol)[0]
            )
        db.screen = []
        parts = (
            [folder / "input"]
            if sample == "rolling"
            else [
                folder / "data" / s
                for s in (
                    ("inputs", "extra", "broad") if sample == "all" else ("reserve",)
                )
            ]
        )
        direct = []
        if sample == "rolling":
            supplement(tape, folder / "supplement")
        for part in parts:
            stats, records = screen(tape, part, sample == "rolling")
            db.screen.extend(stats)
            direct.extend(records)
        direct.sort(key=lambda r: (int(r["end"]), r["symbol"]))
        alt = build(tape, parts[0], rows=direct, modes=("plain", "bounce"))
        db.signals = [alt.table[k] for k in alt.plans]
        # Retain only keys that are in scope for comparison.
        prev = {p.key for p in ref.seq}
        require(prev.isdisjoint(alt.plans))
        for key in ("plans", "pending", "caps", "table", "series", "windows"):
            value = getattr(db, key)
            setattr(
                db,
                key,
                {k: x for k, x in value.items() if k in prev} | getattr(alt, key),
            )
        db.guards = db.guards | alt.guards
        db.events = {"bounce": ref.entries | alt.events["bounce"]}
        require(all(bounds[0] <= p.end < bounds[1] for p in db.plans.values()))
        require(
            all(
                bounds[0] <= e["entry_time"] < e["exit_end"] <= bounds[1]
                for e in db.events["bounce"].values()
            )
        )
        yield tape, db, bounds, starts
