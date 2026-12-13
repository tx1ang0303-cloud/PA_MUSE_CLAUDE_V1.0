"""Post-scan price integrity sensitivity. No changes to the frozen main protocol."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from archive import utc
from compare import export
from entry_sources import digest
from path_sources import api, sources
from retest_minutes import load_minutes, name
from retest_source import COINS
from session_setup import scan
from verify_minute import require


def rebuild(bars, first, last, raw, s, hashes, face):
    rows = np.unique(bars[:, :6], axis=0)
    stamps = np.arange(first, last, 60)
    pos = np.searchsorted(rows[:, 0], stamps)
    missing = np.searchsorted(rows[:, 0], stamps, side="right") != pos + 1
    arr = rows[np.minimum(pos, len(rows) - 1)].copy()
    bad = np.flatnonzero(missing)
    if len(bad):
        for g in np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1):
            y, file = api(raw, s, int(stamps[g[0]]), int(stamps[g[-1]]) + 60, face)
            hashes[file.name] = digest(file)
            arr[g, :5] = y[:, :5]
            arr[g, 5] = y[:, 5]
    require(np.array_equal(arr[:, 0], stamps))
    b = arr.reshape(-1, 240, 6)
    return np.column_stack(
        [
            b[:, -1, 0] + 60,
            b[:, 0, 1],
            b[:, :, 2].max(axis=1),
            b[:, :, 3].min(axis=1),
            b[:, -1, 4],
            (b[:, :, 5].sum(axis=1) > 0).astype(int),
        ]
    )


def construct(src, out, raw, cache):
    raw.mkdir(exist_ok=True)
    out.mkdir()
    spec = json.loads((src / "specs.json").read_text())
    (out / "specs.json").write_bytes((src / "specs.json").read_bytes())
    times = [utc("2022-" + m + "-01") // 1000 for m in ("04", "05", "06", "07", "08")]
    probe = [
        dict(symbol=s, end=t + 900, exit_by=None) for s in COINS for t in times[:-1]
    ]
    files = sources(raw, probe, [cache])
    z = {}
    changes = Counter()
    hashes = {}
    with np.load(src / "frames.npz") as f:
        for s in COINS:
            k = "past_" + s
            x = f[k].copy()
            for j, (a, b) in enumerate(zip(times, times[1:])):
                p = files[name(s, f"2022-0{4 + j}")]
                hashes[p.name] = digest(p)
                bars, _ = load_minutes(p, s)
                y = rebuild(bars, a, b, raw, s, hashes, float(spec[s]["ctVal"]))
                idx = np.flatnonzero((x[:, 0] > a) & (x[:, 0] <= b))
                require(np.array_equal(x[idx, 0], y[:, 0]))
                changes[s] += int(np.any(x[idx, 1:5] != y[:, 1:5], axis=1).sum())
                x[idx, 1:5] = y[:, 1:5]
                # Only positivity of activity is consumed by the candidate generator.
                x[idx, 5] = y[:, 5]
            z[k] = x
    with np.load(src / "rates.npz") as r:
        np.savez_compressed(
            out / "rates.npz", **{k + "_rates": r[k + "_rates"] for k in z}
        )
    np.savez_compressed(out / "frames.npz", **z)
    (out / "rebuild.json").write_text(
        json.dumps(dict(hashes=hashes, changed=changes), sort_keys=True)
    )
    rows = [
        r
        for s in COINS
        for r in scan(z["past_" + s], s, "crypto", float(spec[s]["tickSz"]), "past")
    ]
    export(out / "signals.csv", sorted(rows, key=lambda r: (r["end"], r["symbol"])))
    print("changed", sum(changes.values()), "candidates", len(rows), changes)


if __name__ == "__main__":
    construct(*map(Path, sys.argv[1:]))
