"""Build an additional disjoint session-symbol panel from lagged turnover."""

import json
import sys
from collections import deque
from hashlib import sha256
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import prepare_rows, read
from opening_range import MARKETS, calendar, examine
from probe_signal import feature_rows
from room_features import extract as evidence
from room_forecast import decisions
from room_transfer import ORIGINS, fitted
from route_signal import extract
from route_signal import manifest as prior_manifest
from verify_minute import require


def manifest():
    prior_manifest()
    raw = (
        Path(__file__)
        .with_name("cushion56_protocol.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(raw).hexdigest()
        == "67fe64db166d594f921489befd23469e45a7a9d1ac2134c77f2bb1b58d27d0f5"
    )


def quotes(folder):
    meta = json.loads((folder / "specs.json").read_text())
    with np.load(folder / "sessions.npz") as z:
        data = dict(z)
    require(meta.keys() == data.keys())
    return meta, data


def at(a, s, t):
    return a[slice(*a[:, 0].searchsorted([s, t]))]


def shortlist(ranked):
    # Both original panels and their union have already been examined.
    left = sorted(v for group in ranked for v in sorted(group)[24:])
    return left[:24]


def signals(root):
    manifest()
    pa = root / "prior" / "pa48"
    sets = [quotes(pa / v) for v in ("source", "transfer")]
    symbols = [set(m) for m, _ in sets]
    require(list(map(len, symbols)) == [84, 107] and not symbols[0] & symbols[1])
    meta = sets[0][0] | sets[1][0]
    bars = sets[0][1] | sets[1][1]
    bank = {s: deque(maxlen=10) for s in bars}
    earlier = set()
    oldkeys = set()
    for sub in ("result", "outside", "combined"):
        for rec in loadcsv(pa / sub / "signals.csv"):
            earlier.add((int(rec["session"]), rec["symbol"]))
            oldkeys.add(rec["key"])
    ranks = []
    rows = []
    for a, b in calendar():
        if a >= ORIGINS[0]:
            for market in MARKETS:
                grouped = [
                    sorted(
                        (-sum(v for v, _ in bank[s]), s)
                        for s in scope
                        if meta[s]["market"] == market and len(bank[s]) == 10
                    )
                    for scope in symbols
                ]
                positions = {
                    s: i for group in grouped for i, (_, s) in enumerate(group, 1)
                }
                merged = {
                    s: i for i, (_, s) in enumerate(sorted(grouped[0] + grouped[1]), 1)
                }
                for rank, (value, s) in enumerate(shortlist(grouped), 1):
                    require(
                        positions[s] > 24 and merged[s] > 24 and (a, s) not in earlier
                    )
                    normal = median(v for _, v in bank[s])
                    reason, row = examine(
                        s,
                        market,
                        float(meta[s]["tickSz"]),
                        a,
                        b - 900,
                        at(bars[s], a, b - 900),
                        normal,
                        rank,
                        owner="system",
                    )
                    ranks.append(
                        {
                            "session": a,
                            "market": market,
                            "symbol": s,
                            "rank": rank,
                            "prior": -value,
                            "normal": normal,
                            "status": reason,
                            "original_rank": positions[s],
                            "combined_rank": merged[s],
                        }
                    )
                    if row:
                        require(row["key"] not in oldkeys)
                        rows.append(row)
        for s, m in bars.items():
            z = at(m, a, b)
            if (
                len(z) * 900 != b - a
                or not len(z)
                or sum(z[:, 5]) <= 0
                or max(z[:, 2]) <= min(z[:, 3])
            ):
                bank[s].clear()
            else:
                require(np.array_equal(z[:, 0], np.arange(a, b, 900)))
                bank[s].append(
                    (
                        float(z[:, 5].sum()),
                        float((max(z[:, 2]) - min(z[:, 3])) / z[0, 1]),
                    )
                )
    require(len({x["key"] for x in rows}) == len(rows))
    return sorted(rows, key=lambda x: (x["end"], x["symbol"])), ranks


def attach(root, dest):
    import shutil
    from zipfile import ZipFile

    pa = root / "prior" / "pa48"
    meta = {}
    dest.mkdir()
    with ZipFile(dest / "sessions.npz", "x") as z:
        for folder in ("source", "transfer"):
            info = json.loads((pa / folder / "specs.json").read_text())
            require(meta.keys().isdisjoint(info))
            meta.update(info)
            with ZipFile(pa / folder / "sessions.npz") as part:
                for k in part.namelist():
                    require(Path(k).name == k and k.endswith(".npy"))
                    z.writestr(k, part.read(k))
    (dest / "specs.json").write_text(json.dumps(meta, sort_keys=True))
    shutil.copyfile(root / "new" / "minutes.npz", dest / "minutes.npz")


def panel(root, dest, expected=None):
    rows, ranks = signals(root)
    dest.mkdir()
    with TemporaryDirectory() as work:
        src = Path(work) / "independent"
        attach(root, src)
        prepare_rows(src, dest, rows, ranks)
        db = read(dest)
        train, labels = fitted(root / "fit")
        require(not set(db.plans).intersection(x["key"] for x in train))
        with StudyTape(src) as tape:
            xs = evidence(src, tape, db)
            scored, snapshots = decisions(xs, labels, training=train)
            positive = {x["key"] for x in scored if x["positive"]}
            flags = feature_rows(tape, db, positive)
            prefix = {}
            for k, p in db.plans.items():
                a, _ = tape.prices("range", p.symbol)
                prefix[k] = at(a, p.end - 2700, p.end - 900)
            features = extract(db, src, tape, prefix, {x["key"]: x for x in flags})
            export(dest / "evidence.csv", scored)
            export(dest / "snapshots.csv", snapshots)
            export(dest / "signals52.csv", flags)
            export(dest / "structure.csv", features)
    print(len(ranks), len(rows), len(flags), len(positive), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    panel(*map(Path, sys.argv[1:]))
