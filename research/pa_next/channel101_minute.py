"""Fill missing minutes around micro channel plans from retained local snapshots."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from channel101_signal import check, scan
from compare import loadcsv
from trend70_data import JOIN, START, digest
from value75_minute import compare
from value75_panel import DIRS, panel
from verify_minute import require
from wave71_rank import DAY, FOUR


def build(parent, work, study, dest):
    check()
    times = defaultdict(set)
    for r in loadcsv(study / "signals.csv"):
        if r["pool"] == "joint" and r["mode"] == "minute":
            times[r["s"]].add(int(r["t"]))
    for pool in ["joint"]:
        data, specs, ranks = panel(
            parent / "raw/baseline", parent / "raw/outside", pool
        )
        plans = scan(data, specs, ranks, START, JOIN)
        for p in plans:
            times[p.s].add(p.t)
        print(pool, len(plans), flush=True)
    old = parent / "raw/outside/minutes.npz"
    require(digest(old) == json.loads(old.with_suffix(".json").read_text())["sha"])
    extra = {}
    with np.load(old) as prior:
        for s, ts in sorted(times.items()):
            cols = [
                np.load(v, mmap_mode="r")
                for k in ("forward15/y25", "stability14/cache", *DIRS)
                if (v := work / k / (s + ".npy")).exists()
            ]
            require(len(cols) > 0)
            parts = []
            for a in cols:
                right = 0
                for v in sorted(ts):
                    stop = min(v + DAY * 3 + 3 * FOUR, JOIN)
                    if stop > right:
                        i, j = a[:, 0].searchsorted([max(v, right), stop])
                        if i < j:
                            parts.append(a[i:j].copy())
                        right = stop
            joined = np.vstack(parts)
            require(np.all(np.diff(joined[:, 0]) >= 60))
            compare(joined, data[s][0])
            if s in prior.files:
                b = prior[s]
                _common, indices, k = np.intersect1d(
                    joined[:, 0], b[:, 0], return_indices=True
                )
                require(np.array_equal(joined[indices], b[k]))
                joined = np.delete(joined, indices, axis=0)
            if len(joined):
                extra[s] = joined
    dest.mkdir()
    file = dest / "additional.npz"
    with file.open("xb") as z:
        np.savez_compressed(z, **extra)
    report = {
        "sha": digest(file),
        "names": len(extra),
        "bars": sum(map(len, extra.values())),
    }
    (dest / "index.json").write_text(
        json.dumps(report, sort_keys=True), encoding="utf8"
    )
    print(report)


def load(parent, dest, data, ps):
    f = dest / "additional.npz"
    stats = json.loads((dest / "index.json").read_text())
    require(digest(f) == stats["sha"])
    old = parent / "raw/outside/minutes.npz"
    require(digest(old) == json.loads(old.with_suffix(".json").read_text())["sha"])
    names = {p.s for p in ps if p.t < JOIN}
    paths = {}
    with np.load(old) as prior, np.load(f) as ext:
        require(len(ext.files) == stats["names"])
        for s in sorted(names):
            a = np.vstack([z[s] for z in (prior, ext) if s in z.files])
            a = a[a[:, 0].argsort()]
            require(
                np.isfinite(a).all()
                and np.all(np.diff(a[:, 0]) >= 60)
                and np.all(a[:, 0] % 60 == 0)
            )
            compare(a, data[s][0])
            paths[s] = (a, data[s][1])
    return paths


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
