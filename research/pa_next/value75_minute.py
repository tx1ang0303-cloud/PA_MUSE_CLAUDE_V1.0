"""Use minutes only for execution. Never derive signals from selected paths."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare import compress
from trend70_data import JOIN, digest
from value75_panel import DIRS, POOLS, panel
from value75_signals import build
from verify_minute import require
from wave71_rank import DAY, FOUR


def compare(a, b):
    q = compress(a)
    ids = b[:, 0].searchsorted(q[:, 0])
    require(np.all(ids < len(b)) and np.allclose(b[ids], q, rtol=1e-10, atol=1e-12))


def collect(root, additional, work, dest):
    times = defaultdict(set)
    for pool in POOLS:
        data, specs, ranks = panel(root, additional, pool)
        ps = build(data, specs, ranks)
        print(pool, len(ps), flush=True)
        for p in ps:
            if p.t < JOIN:
                times[p.s].add(p.t)
    result = {}
    for s, ts in sorted(times.items()):
        columns = []
        for name in ("forward15/y25", "stability14/cache", *DIRS):
            path = work / name / (s + ".npy")
            if path.exists():
                columns.append(np.load(path, mmap_mode="r"))
        require(columns)
        pieces = []
        for col in columns:
            t = col[:, 0]
            right = 0
            for v in sorted(ts):
                stop = min(v + DAY * 3 + 3 * FOUR, JOIN)
                if stop <= right:
                    continue
                i, j = t.searchsorted([max(v, right), stop])
                if i < j:
                    pieces.append(col[i:j].copy())
                right = stop
        a = np.vstack(pieces)
        require(np.diff(a[:, 0]).min() >= 60)
        compare(a, data[s][0])
        result[s] = a
    file = dest / "minutes.npz"
    with file.open("xb") as f:
        np.savez_compressed(f, **result)
    stats = {
        "sha": digest(file),
        "names": len(result),
        "bars": sum(len(a) for a in result.values()),
    }
    (dest / "minutes.json").write_text(json.dumps(stats))
    print(stats, flush=True)


def minutes(directory, data, ps):
    f = directory / "minutes.npz"
    m = json.loads((directory / "minutes.json").read_text())
    require(m["sha"] == digest(f))
    names = {p.s for p in ps if p.t < JOIN}
    paths = {}
    with np.load(f) as z:
        require(len(z.files) == m["names"] and names.issubset(z.files))
        for s in sorted(names):
            a = z[s]
            require(
                np.isfinite(a).all()
                and np.diff(a[:, 0]).min() >= 60
                and (a[:, 0] % 60 == 0).all()
            )
            compare(a, data[s][0])
            paths[s] = (a, data[s][1])
    return paths


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
