"""Extend each triggered intent beyond its recorded exit. Only public OKX history."""

import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from archive import LIMITS, TZ, fetch_one, inventory, retrieve
from balance_study import StudyTape
from compare import loadcsv
from entry_sources import digest, verify
from retest_minutes import load_minutes, name
from verify_minute import require


def interval(r):
    t = int(r["end"])
    return t - 900, (int(r["exit_by"]) + 900 if r["exit_by"] else t + 74 * 3600)


def month(t):
    return datetime.fromtimestamp(t, TZ).strftime("%Y-%m")


def wanted(rows):
    groups = defaultdict(set)
    for r in rows:
        left, right = interval(r)
        for m in {month(left), month(right - 1)}:
            if m < "2026-12":
                groups[m].add(r["symbol"])
    return groups


def sources(target, rows, look):
    groups = wanted(rows)
    paths = {}
    for parent in [target, *look]:
        for p in parent.rglob("*-USDT-SWAP-candlesticks-*.zip"):
            paths.setdefault(p.name, p)
    selected = {}
    for m, syms in sorted(groups.items()):
        missing = sorted(s for s in syms if name(s, m) not in paths)
        if missing:
            year, mon = map(int, m.split("-"))
            stop = f"{year + (mon == 12)}-{mon % 12 + 1:02d}-01"
            for start in range(0, len(missing), 5):
                batch = missing[start : start + 5]
                links = dict(inventory(batch, m + "-01", stop, 2))
                for s in batch:
                    key = name(s, m)
                    if key not in links:
                        continue
                    n, h = fetch_one(target, (key, links[key]))
                    if n == key and len(h) == 64:
                        paths[key] = target / key
            print(m, len(missing), flush=True)
        for s in sorted(syms):
            k = name(s, m)
            if k in paths:
                selected[k] = paths[k]
    return selected


def api(target, s, start, end, face):
    require(
        start % 60 == end % 60 == 0 and s.isalnum() and 0 < end - start <= 75 * 3600
    )
    file = target / f"{s}_{start}_{end}.npy"
    if not file.exists():
        cursor = end
        data = []
        while cursor > start:
            url = "https://www.okx.com/api/v5/market/history-candles?" + urlencode(
                dict(
                    instId=s + "-USDT-SWAP",
                    bar="1m",
                    limit=min(300, (cursor - start) // 60),
                    after=cursor * 1000,
                )
            )
            for j in range(5):
                result = json.loads(retrieve(url))
                if result.get("code") == "0":
                    break
                time.sleep(2**j)
            require(result.get("code") == "0" and result["data"])
            block = [(int(r[0]) // 1000, *map(float, r[1:])) for r in result["data"]]
            require(max(r[0] for r in block) < cursor)
            cursor = min(r[0] for r in block)
            data.extend(r for r in block if r[0] >= start)
        arr = np.array(sorted(data), float)
        verify(arr, 60, start, end, face)
        with file.open("xb") as f:
            np.save(f, arr, allow_pickle=False)
    return verify(np.load(file), 60, start, end, face), file


def trend_minutes(raw, paths, rows, spec, hashes):
    blocks = defaultdict(list)
    for r in rows:
        blocks[r["symbol"]].append(r)
    for s, g in sorted(blocks.items()):
        face = float(spec[s]["ctVal"])
        records = []
        for k, p in paths.items():
            if not k.startswith(s + "-"):
                continue
            hashes[k] = digest(p)
            a, invalid = load_minutes(p, s)
            mask = np.isnan(a[:, 8])
            quote = np.where(mask, a[:, 3] * a[:, 5] * face, a[:, 8])
            valid = (quote >= a[:, 3] * a[:, 5] * face * (1 - 1e-5) - 1e-6) & (
                quote <= a[:, 2] * a[:, 5] * face * (1 + 1e-5) + 1e-6
            )
            x = a[:, :6].copy()
            x[:, 5] = quote
            records.append(x[valid])
        all_rows = (
            np.unique(np.concatenate(records), axis=0) if records else np.empty((0, 6))
        )
        for r in g:
            left, right = interval(r)
            grid = np.arange(left, right, 60)
            i, j = [
                np.searchsorted(all_rows[:, 0], grid, side=side)
                for side in ("left", "right")
            ]
            clean = j == i + 1
            z = np.empty((len(grid), 6))
            z[clean] = all_rows[i[clean]]
            missing = np.flatnonzero(~clean)
            if len(missing):
                print(s, left, "supplement", len(missing), flush=True)
                for ids in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
                    z[ids], file = api(
                        raw, s, int(grid[ids[0]]), int(grid[ids[-1]]) + 60, face
                    )
                    hashes[file.name] = digest(file)
            require(np.array_equal(z[:, 0], grid) and np.isfinite(z).all())
            yield r["key"], z


def assemble(parent, retest, raw, dest, look):
    raw.mkdir(exist_ok=True)
    LIMITS["www.okx.com"] = 0.53
    src = parent / "inputs"
    events = json.loads((parent / "reference/evidence/events.json").read_text())[
        "plain"
    ]
    rows = loadcsv(src / "plans.csv")
    chosen = [r for r in rows if r["source"] == "trend" and r["key"] in events]
    require(len(chosen) == 171 and len(events) == 500 and len(rows) == 2481)
    spec = json.loads((src / "specs.json").read_text())
    paths = sources(raw, chosen, look)
    hashes = {
        "PA35": digest(retest / "inputs/minutes.npz"),
        "PA36": digest(src / "minutes.npz"),
    }
    print("archives", len(paths), flush=True)
    full = dict(trend_minutes(raw, paths, chosen, spec, hashes))
    counters = defaultdict(int)
    parts = defaultdict(list)
    with StudyTape(retest / "inputs") as rt, StudyTape(src) as tape:
        for r in rows:
            k = r["key"]
            tag = r["series"] + "_" + r["symbol"]
            data, f = tape.prices(r["series"], r["symbol"])
            start, end = interval(r)
            if k not in events:
                end = int(r["expiry"])
                z = data[slice(*data[:, 0].searchsorted([start, end]))]
            elif r["source"] == "retest":
                b, _ = rt.prices(r["sample"], r["symbol"])
                z = b[slice(*b[:, 0].searchsorted([start, end]))]
            else:
                z = full[k]
            require(
                np.array_equal(z[:, 0], np.arange(start, end, 60))
                and np.isfinite(z).all()
            )
            old = data[slice(*data[:, 0].searchsorted([start, end]))]
            ix = z[:, 0].searchsorted(old[:, 0])
            if not np.array_equal(z[ix, :5], old[:, :5]):
                changed = np.any(z[ix, :5] != old[:, :5], axis=1)
                print(
                    "conflict",
                    k,
                    int(changed.sum()),
                    old[changed][0],
                    z[ix[changed]][0],
                )
                raise ValueError("conflicting OHLC")
            require(np.array_equal(z[ix, 5] > 0, old[:, 5] > 0))
            counters["checked"] += len(ix)
            counters["turnover_different"] += int((z[ix, 5] != old[:, 5]).sum())
            # Preserve archived quote turnover at all previous decision points.
            z = z.copy()
            z[ix] = old
            if k in events:
                counters["full"] += len(z)
                counters["post_exit"] += int((z[:, 0] >= events[k]["exit_end"]).sum())
            parts[tag].append(z)
            parts[tag + "_rates"] = [f]
    arrays = {}
    for k, p in parts.items():
        vals = np.unique(np.concatenate(p), axis=0)
        require(np.all(np.diff(vals[:, 0]) > 0))
        arrays[k] = vals
    dest.mkdir()
    for file in ["plans.csv", "specs.json"]:
        (dest / file).write_bytes((src / file).read_bytes())
    np.savez_compressed(dest / "minutes.npz", **arrays)
    (dest / "sources.json").write_text(
        json.dumps(dict(hashes=hashes, counts=counters), sort_keys=True)
    )
    print("coverage", dict(counters))


if __name__ == "__main__":
    import sys

    a, b, raw, out, *cache = map(Path, sys.argv[1:])
    assemble(a, b, raw, out, cache)
