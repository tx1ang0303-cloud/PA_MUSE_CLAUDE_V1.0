"""Build rolling PA40 markets from public archival files without reading trade outcomes."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from archive import utc
from compare import export, loadcsv
from entry_sources import digest
from retest_minutes import compact
from session_setup import scan
from session_source import obtain
from verify_minute import require


def months():
    return [
        utc(f"{y}-{i:02d}-01") // 1000
        for y in (2024, 2025, 2026)
        for i in range(1, 13)
        if 202408 <= 100 * y + i <= 202612
    ]


def ranks(archive):
    # Frame times are closing instants. Include the close at the boundary.
    calendar = months()
    data = defaultdict(list)
    for k in sorted(archive.files):
        s = k[5:]
        a = archive[k]
        group = "stock" if a[0, 7] > 0 else "crypto"
        require(np.all(np.diff(a[:, 0]) > 0) and np.isfinite(a).all())
        for first, start, end in zip(calendar, calendar[1:], calendar[2:]):
            i, j = a[:, 0].searchsorted([first, start], side="right")
            z = a[i:j]
            if len(z) >= 100 and z[:, 5].min() > 0 and np.all(np.diff(z[:, 6]) == 1):
                data[start, end, group].append(
                    (-float(z[:, 5].sum()), s, len(z), int(z[-1, 0]))
                )
    for (start, end, group), rows in sorted(data.items()):
        require(len(rows) == len({r[1] for r in rows}))
        for rank, (volume, s, length, last) in enumerate(sorted(rows), 1):
            yield {
                "start": start,
                "end": end,
                "market": group,
                "symbol": s,
                "amount": -volume,
                "bars": length,
                "last": last,
                "rank": rank,
            }


def eligible(rows, *, cutoff=20, after=0):
    require(
        type(cutoff) is int
        and type(after) is int
        and (after, cutoff) in ((0, 20), (0, 40), (40, 60))
    )
    result = defaultdict(list)
    for r in rows:
        if after < int(r["rank"]) <= cutoff:
            result[r["symbol"]].append((int(r["start"]), int(r["end"])))
    return result


def observations(folder, *, cutoff=20, after=0):
    todo = eligible(loadcsv(folder / "ranking.csv"), cutoff=cutoff, after=after)
    meta = json.loads((folder / "specs.json").read_text())
    rows = []
    with np.load(folder / "frames.npz") as f:
        for s, windows in sorted(todo.items()):
            z = f["late_" + s]
            # Scan only each active interval with enough prior history, then trim.
            for a, b in windows:
                i, j = z[:, 0].searchsorted([a, b])
                for r in scan(
                    z[max(0, i - 50) : j],
                    s,
                    "stock" if z[0, 7] else "crypto",
                    float(meta[s]["tickSz"]),
                    "late",
                ):
                    if a <= r["end"] < b:
                        rows.append(r)
    require(len(rows) == len({r["key"] for r in rows}))
    return sorted(rows, key=lambda x: (x["end"], x["symbol"]))


def make(base, pa39, folder, *, cutoff=20, after=0):
    folder.mkdir()
    excluded = set()
    for cohort in ("inputs", "extra"):
        excluded.update(json.loads((pa39 / cohort / "specs.json").read_text()))
    spec = json.loads((base / "specs.json").read_text())
    with np.load(base / "frames.npz") as f:
        archive = {
            k: f[k]
            for k in sorted(f.files)
            if k[:5] in ("2024_", "2025_", "2026_") and k[5:] not in excluded
        }
    np.savez_compressed(folder / "ranking_inputs.npz", **archive)
    with np.load(folder / "ranking_inputs.npz") as f:
        table = list(ranks(f))
    export(folder / "ranking.csv", table)
    keep = eligible(table, cutoff=cutoff, after=after)
    if after:
        (folder / "band.json").write_text(json.dumps([after, cutoff]))
    print(len(keep), sum(len(v) for v in keep.values()), flush=True)
    (folder / "specs.json").write_text(
        json.dumps({s: spec[s] for s in keep}, sort_keys=True)
    )
    origin = {p: digest(base / p) for p in ("specs.json", "frames.npz", "minutes.npz")}
    (folder / "origins.json").write_text(json.dumps(origin, sort_keys=True))
    frames = {}
    for s in sorted(keep):
        a = np.concatenate([archive[k] for k in sorted(archive) if k[5:] == s])
        require(np.all(np.diff(a[:, 0]) > 0))
        frames["late_" + s] = a
    np.savez_compressed(folder / "frames.npz", **frames)
    signals = observations(folder, cutoff=cutoff, after=after)
    export(folder / "signals.csv", signals)
    print(
        "signals",
        len(signals),
        sum(r["market"] == "stock" for r in signals),
        flush=True,
    )


def settlements(base, folder, raw):
    from archive import fetch_one, inventory
    from edge_archive import read_month

    raw.mkdir(exist_ok=True)
    meta = defaultdict(list)
    for r in loadcsv(folder / "signals.csv"):
        t = int(r["end"])
        meta[r["symbol"]].append(
            (t - 28800, min(t + 74 * 3600, int(r["exit_by"] or t + 74 * 3600)))
        )
    z = {}
    hashes = {}
    with np.load(base / "minutes.npz") as f:
        for s, spans in sorted(meta.items()):
            series = []
            for y in (2024, 2025, 2026):
                k = str(y) + "_" + s + "_rates"
                if k in f:
                    series.append(f[k])
                    continue
                for m in range(1, 13):
                    first = f"{y}-{m:02d}-01"
                    end = f"{y + int(m == 12)}-{m % 12 + 1:02d}-01"
                    if not any(
                        a < utc(end) // 1000 and b >= utc(first) // 1000
                        for a, b in spans
                    ):
                        continue
                    for pair in inventory([s], first, end, 3):
                        name, h = fetch_one(raw, pair)
                        hashes[name] = h
                        series.append(read_month(raw / name, h, s, "fundingrates"))
            a = np.concatenate(series)
            a = a[np.argsort(a[:, 0])]
            require(np.all(np.diff(a[:, 0]) > 0) and np.isfinite(a).all())
            for l, r in spans:
                v = a[(a[:, 0] >= l) & (a[:, 0] <= r), 0]
                if max(np.diff(np.r_[l, v, r])) > 28800:
                    raise ValueError((s, l, r, v))
            z["late_" + s + "_rates"] = a
    np.savez_compressed(folder / "rates.npz", **z)
    (folder / "funding.json").write_text(json.dumps(hashes, sort_keys=True))
    print("rates", len(z), len(hashes), flush=True)


if __name__ == "__main__":
    step, *args = sys.argv[1:]
    items = list(map(Path, args))
    if step == "reserve":
        make(*items, cutoff=60, after=40)
    elif step == "extend":
        make(*items, cutoff=40)
    elif step == "read":
        compact(
            *items,
            symbols=sorted({r["symbol"] for r in loadcsv(items[0] / "signals.csv")}),
        )
    else:
        {"make": make, "rates": settlements, "get": obtain}[step](*items)
