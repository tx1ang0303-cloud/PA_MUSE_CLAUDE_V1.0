"""Prespecified disjoint UTC crypto clocks for the PA56 paper account."""

import json
import sys
from collections import deque
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from archive import utc
from attempt_run import inventory
from balance_study import StudyTape
from compare import export
from cushion_panel import at
from cushion_panel import manifest as old
from opening_paths import prepare_rows, read
from opening_range import START, examine
from probe_signal import feature_rows
from recent_inputs import END
from room_features import describe
from room_forecast import decisions, realized
from room_transfer import fitted
from route_signal import extract
from verify_minute import require

CLOCKS = (0, 7)


def manifest():
    old()
    require(
        sha256(
            Path(__file__)
            .with_name("clock57_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "41632eeba2af5d4b5bcac1b175df0ab7a02c96d93119e7d529bcc4f10e5737e2"
    )


def windows(hour):
    if type(hour) is not int or hour not in CLOCKS:
        raise ValueError("invalid crypto clock")
    t = utc("2024-08-01") // 1000 + 28800 + 3600 * hour
    while t + 23400 <= END:
        yield t, t + 23400
        t += 86400


def inputs(src):
    meta = json.loads((src / "specs.json").read_text())
    with np.load(src / "sessions.npz") as z:
        bars = dict(z)
    require(
        len(bars) == 104
        and set(bars) == {k for k, r in meta.items() if r["market"] == "crypto"}
    )
    stamps = np.sort(
        np.concatenate([np.arange(a, b, 900) for h in CLOCKS for a, b in windows(h)])
    )
    for a in bars.values():
        t, o, h, l, c, q = a.T
        require(
            np.array_equal(t, stamps[stamps >= t[0]])
            and np.isfinite(a).all()
            and np.all(
                (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (q >= 0)
            )
        )
    return meta, bars


def scan(src):
    manifest()
    meta, bars = inputs(src)
    signals = []
    ranks = []
    for h in CLOCKS:
        history = {s: deque(maxlen=10) for s in bars}
        for start, end in windows(h):
            if start >= START:
                eligible = sorted(
                    (-sum(t for t, _ in x), s)
                    for s, x in history.items()
                    if len(x) == 10
                )
                for rank, (neg, s) in enumerate(eligible[:24], 1):
                    normal = median(r for _, r in history[s])
                    status, p = examine(
                        s,
                        "crypto",
                        float(meta[s]["tickSz"]),
                        start,
                        end - 900,
                        at(bars[s], start, end - 900),
                        normal,
                        rank,
                        owner="system",
                    )
                    ranks.append(
                        {
                            "session": start,
                            "hour": h,
                            "symbol": s,
                            "rank": rank,
                            "prior": -neg,
                            "normal": normal,
                            "status": status,
                        }
                    )
                    if p:
                        signals.append(p)
            for s, a in bars.items():
                r = at(a, start, end)
                if len(r) != 26 or r[:, 5].sum() <= 0 or max(r[:, 2]) <= min(r[:, 3]):
                    history[s].clear()
                else:
                    history[s].append(
                        (
                            float(r[:, 5].sum()),
                            float((max(r[:, 2]) - min(r[:, 3])) / r[0, 1]),
                        )
                    )
    require(len({r["key"] for r in signals}) == len(signals))
    return sorted(signals, key=lambda r: (r["end"], r["symbol"])), ranks


def geometry(src, tape, db):
    _, bars = inputs(src)
    out = []
    prefix = {}
    for k, p in db.plans.items():
        row = db.table[k]
        start = int(row["session"])
        require(
            start % 86400 in (0, 25200)
            and start + 4500 <= p.end <= start + 14400
            and p.market == "crypto"
        )
        a = bars[p.symbol]
        prior = []
        for i in range(20, 0, -1):
            day = start - 86400 * i
            z = at(a, day, day + 23400)
            if len(z) == 26:
                prior.append((day, day + 23400, z))
        m, _ = tape.prices("range", p.symbol)
        prefix[k] = at(m, p.end - 2700, p.end - 900)
        r = describe(
            p,
            float(tape.meta[p.symbol]["tickSz"]),
            start,
            start + 23400,
            prior,
            at(a, start, p.end),
            at(m, p.end - 900, p.end),
            owner="system",
        )
        out.append(dict(**r, rank=int(row["rank"]), family=row["family"]))
    return out, prefix


def run(src, dest, expected=None):
    rows, ranking = scan(src)
    dest.mkdir()
    prepare_rows(src, dest, rows, ranking)
    db = read(dest)
    ny = read(src / "ny")
    require(db.plans.keys().isdisjoint(ny.plans))
    train, labels = fitted(src / "fit")
    with StudyTape(src) as tape:
        xs, prefix = geometry(src, tape, db)
        outcomes = realized(db, tape)
        fixed, models = decisions(xs, labels, training=train)
        local, more = decisions(xs, outcomes)
        flags = feature_rows(tape, db, {x["key"] for x in fixed if x["positive"]})
        shape = extract(db, src, tape, prefix, {x["key"]: x for x in flags})
    for name, entries in {
        "evidence": fixed,
        "snapshots": models,
        "local": local,
        "adapted": more,
        "structure": shape,
        "signals52": flags,
        "resolved": list(outcomes.values()),
    }.items():
        export(dest / (name + ".csv"), entries)
    print(len(rows), len(xs), len(outcomes), len(ranking), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
