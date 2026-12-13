"""Frozen 15m decisions and 15m or 1m execution. Extra months for falsification."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from floor72_run import MAIN, MINUTE, STANDARD, subset
from follow73_data import attach, core, minute
from swing74_entry import plans
from trend70_data import JOIN, START, day, digest, load
from trend70_run import PERIODS
from verify_minute import require
from wave71_history import WINDOWS, archive, old, valid, verify
from wave71_rank import DAY

EXTRA = {
    "add_" + k: [
        k[:5] + str(int(k[5:]) - 1).zfill(2),
        k,
        k[:5] + str(int(k[5:]) + 1).zfill(2),
    ]
    for k in ("2022-09", "2023-05", "2023-09", "2023-10", "2023-11", "2024-08")
}


def make(root, work, dest):
    _, specs, _ = load(root / "pa71/inputs")
    dest.mkdir()
    manifest = {}
    for label, (warm, month, end) in EXTRA.items():
        files = {}
        for s, x in sorted(specs.items()):
            if x["market"] != "crypto":
                continue
            raw = old(work, s, "long", [warm, month])
            if raw is None:
                continue
            a, f = raw
            require(valid(a, f, day(end + "-01")) and a[0, 0] == day(warm + "-01"))
            files[s], files[s + "_rates"] = a, f
        require(len(files) >= 16)
        p = dest / (label + ".npz")
        np.savez_compressed(p, **files)
        manifest[label] = [digest(p), len(files) // 2]
    (dest / "sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(manifest)


def extra(directory, specs, label):
    warm, start, stop = EXTRA[label]
    lo, hi = day(start + "-01"), day(stop + "-01")
    manifest = json.loads((directory / "sources.json").read_text())
    path = directory / (label + ".npz")
    require(set(manifest) == set(EXTRA) and digest(path) == manifest[label][0])
    data = {}
    pools = defaultdict(list)
    with np.load(path) as z:
        for s in z.files:
            if s.endswith("_rates"):
                continue
            a, f = z[s], z[s + "_rates"]
            require(
                valid(a, f, hi)
                and a[0, 0] == day(warm + "-01")
                and specs[s]["market"] == "crypto"
            )
            data[s] = (a, f)
            for i in np.flatnonzero((a[:, 0] + 28800) % DAY == 0):
                if i + 95 >= len(a) or a[i + 95, 0] - a[i, 0] != DAY - 900:
                    continue
                volume = a[i : i + 96, 5].sum()
                if volume > 0:
                    pools[int(a[i, 0]) + DAY].append((-volume, s))
    require(len(data) == manifest[label][1])
    rank = {
        (s, dt): i
        for dt, pool in pools.items()
        for i, (_, s) in enumerate(sorted(pool), 1)
    }
    return data, rank, lo, hi


def sets(root, extra_dir):
    base = root / "pa71"
    ps, data, specs = core(base)
    verify(base / "history")
    cases = plans(ps, data, specs)
    for name, (lo, hi) in PERIODS.items():
        yield name, cases, data, specs, lo, hi, MAIN, data
    for name in list(WINDOWS) + list(EXTRA):
        if name in WINDOWS:
            start, end, *_ = WINDOWS[name]
            lo, hi = day(start), day(end)
            earlier, rank = archive(base / "history", name, specs)
        else:
            earlier, rank, lo, hi = extra(extra_dir, specs, name)
        ideas = attach(subset(earlier, specs, rank, lo, hi), earlier)
        yield (
            name,
            plans(ideas, earlier, specs),
            earlier,
            specs,
            lo,
            hi,
            STANDARD,
            earlier,
        )
    yield "common", cases, data, specs, START, JOIN, STANDARD, data
    yield (
        "common",
        cases,
        minute(base, root / "added", data),
        specs,
        START,
        JOIN,
        MINUTE,
        data,
    )


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))
