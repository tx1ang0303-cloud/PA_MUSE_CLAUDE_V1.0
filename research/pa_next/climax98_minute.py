"""Extract public minute intervals only around the joint plan set."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from boost92_review import group
from climax98_signal import check, scan
from pause95_stock import unpack
from trend70_data import JOIN, START, digest
from value75_minute import compare
from value75_panel import DIRS, panel
from verify_minute import require
from wave71_rank import DAY, FOUR


def build(parent, work, folder, dest):
    check()
    times = defaultdict(set)
    for pool in ("joint",):
        data, specs, ranks = panel(
            parent / "raw/baseline", parent / "raw/outside", pool
        )
        seq = group(folder / "seed", "signals")["joint", "common", "minute", "bank"]
        plans = [unpack(z) for z in seq] + scan(data, specs, ranks, START, JOIN)
        print(Counter((p.m, p.source) for p in plans), flush=True)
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


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
