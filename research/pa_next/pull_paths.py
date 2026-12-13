"""PA47 paper-only decisions. Preserve ranking, expiry, targets and initial stop."""

import json
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from allocation import quality, split_rooms
from balance_study import StudyTape
from exits import grid
from legs_inputs import rates
from opening_paths import prepare, read
from recent_inputs import END
from regime_study import replay
from verify_minute import require, same
from window_order import Pending

STYLES = (
    "trigger",
    "test_edge",
    "edge",
    "test_mid",
    "mid",
    "test_edge_lag",
    "edge_lag",
)
MODES = {"runner": "runner", "fast": "mid_immediate", "halfway": "mid_halfway"}


def labels(style):
    if style not in STYLES:
        raise ValueError("unknown order method")
    if style == "trigger":
        return tuple(MODES)
    return ("runner", "fast") if not style.endswith("_lag") else ("runner",)


def price_plan(p, edge, prior, tick, style, *, owner):
    if (
        style not in STYLES[1:]
        or owner != "system"
        or tick <= 0
        or not np.isfinite([tick, edge, *prior]).all()
        or len(prior) != 6
        or prior[0] != p.end - 900
        or prior[5] <= 0
        or not quality(p)
    ):
        raise ValueError("unsupported decision")
    d = p.side
    px = (
        D(str(edge)) + d * D(str(tick))
        if "edge" in style
        else (D(str(prior[2])) + D(str(prior[3]))) / 2
    )
    limit = grid(px, tick, -d)
    if (
        d * (D(str(prior[4])) - D(str(limit))) < D(str(tick))
        or d * (limit - p.stop) <= 0
        or d * (p.entry - limit) <= 0
    ):
        return None
    q = replace(p, entry=limit)
    if not quality(q):
        return None
    a, b = split_rooms(q, fee_bps=19)
    return q if 2 * a >= 1 and b >= 1 else None


def outcome(p, q, bars, style, tick, cap):
    """At most one resting order. Arm after a completed break, never after its expiry."""
    require(
        style in STYLES[1:]
        and cap >= 90
        and q.end == p.end
        and q.expiry == p.expiry
        and bars.shape == (15, 6)
    )
    lag = int(style.endswith("_lag")) * 60
    arm = 0 if style.startswith("test_") else p.end + lag

    def done(code, hit=0, broken=0):
        return Pending(code, hit + 60 if hit else p.expiry, cap, 0, hit, broken), arm

    d = p.side
    for i, (ts, op, hi, lo, c, v) in enumerate(bars):
        t = int(ts)
        require(
            ts == t == p.end + 60 * i
            and v >= 0
            and np.isfinite([op, hi, lo, c, v]).all()
            and 0 < lo <= min(op, c) <= max(op, c) <= hi
        )
        if v == 0:
            continue
        fav, adv = (hi, lo) if d == 1 else (lo, hi)
        used = d * (fav - p.partial) >= 0
        if not arm or t < arm:
            if d * (adv - p.stop) <= 0:
                return done("broken", broken=t)
            if used:
                return done("spent")
            if not arm and d * (c - p.entry) > 0:
                arm = t + 60 + lag
            continue
        if d * (op - p.partial) >= 0:
            return done("spent")
        if d * (q.entry - adv) >= tick * (1 - 1e-8):
            return done("trigger", t)
        if used:
            return done("spent")
    return done("expired" if arm and arm < p.expiry else "unconfirmed")


def build(src, out, style):
    db = read(out)
    states = {}
    if style != "trigger":
        with np.load(src / "sessions.npz") as archive:
            bars = dict(archive)
        db.candles = {
            k: bars[p.symbol][bars[p.symbol][:, 0].searchsorted(p.end - 900)]
            for k, p in db.plans.items()
        }
    with StudyTape(src) as tape:
        for k, p in db.plans.items():
            s = p.symbol
            m, f = tape.prices("range", s)
            i = m[:, 0].searchsorted(p.end)
            tick = float(tape.meta[s]["tickSz"])
            r = db.table[k]
            is_original = style == "trigger"
            if is_original:
                q, z, arm = p, db.pending[k], p.end
            else:
                q = price_plan(
                    p, float(r["edge"]), db.candles[k], tick, style, owner="system"
                )
                if not q:
                    continue
                z, arm = outcome(p, q, m[i : i + 15], style, tick, db.caps[k])
            node = states[k] = {
                "entry": q.entry,
                "pending": vars(z),
                "arm": arm,
                "events": {},
            }
            if not z.hit:
                continue
            results = node["events"]
            for mode in ("base", *labels(style)):
                if is_original and mode in ("base", "runner"):
                    event = db.events[mode][k]
                else:
                    event = replay(
                        q,
                        r,
                        tape.meta,
                        set(),
                        m,
                        rates(f, q.end),
                        rule="reserve",
                        overlay="staged",
                        not_before=arm,
                        entry_test=None if is_original else "resting",
                        wait_minutes=15,
                        take_bounce=True,
                        trial=MODES.get(mode),
                    )
                require(
                    event
                    and event["entry_time"] == z.hit
                    and not event["missing"]
                    and event["exit_end"] <= END
                    and q.side * (event["stop"] - q.stop) >= 0
                )
                if not is_original:
                    same(event["entry"], q.entry)
                if results:
                    require(
                        event["exit_end"]
                        <= results["base" if mode == "runner" else "runner"]["exit_end"]
                    )
                    for name in ("entry", "initial_stop", "half", "target", "unit"):
                        same(event[name], results["base"][name])
                results[mode] = event
    (out / f"{style}.json").write_text(
        json.dumps(states, sort_keys=True, allow_nan=False, default=lambda x: x.item())
    )
    print(
        style, len(states), sum(bool(n["events"]) for n in states.values()), flush=True
    )


def load(out, style, db):
    state = json.loads((out / f"{style}.json").read_text())
    q = SimpleNamespace(**vars(db))
    # The JSON object is sorted by key. Restore the signal clock before admission.
    q.plans = {
        k: replace(p, entry=state[k]["entry"])
        for k, p in db.plans.items()
        if k in state
    }
    require(len(q.plans) == len(state))
    q.pending = {k: Pending(**z["pending"]) for k, z in state.items()}
    q.events = {
        rule: {k: z["events"][rule] for k, z in state.items() if z["events"]}
        for rule in ("base", *labels(style))
    }
    return q


def setup(src, dest):
    from concurrent.futures import ProcessPoolExecutor

    dest.mkdir()
    prepare(src, dest)
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(build, src, dest, s) for s in STYLES]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    import sys

    setup(*map(Path, sys.argv[1:]))
