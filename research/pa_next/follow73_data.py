"""Closed entry zones and extended minute paths, never an exchange connection."""

import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from floor72_run import MAIN, MINUTE, STANDARD, subset
from trend70_data import CUT, JOIN, START, day, digest, load
from trend70_run import PERIODS
from verify_minute import require
from wave71_history import WINDOWS, archive, verify
from wave71_rank import DAY, FOUR, Idea, blocks


def check():
    extra = (
        Path(__file__)
        .with_name("follow73_addendum.txt")
        .read_text(encoding="utf8")
        .encode()
    )
    require(
        hashlib.sha256(extra).hexdigest()
        == "6e0d2fd3e3a14365ac741647d3bee523661655631b6c30a34405262857d06f97"
    )
    b = (
        Path(__file__)
        .with_name("follow73_protocol.txt")
        .read_text(encoding="utf8")
        .encode()
    )
    require(
        hashlib.sha256(b).hexdigest()
        == "7c9d4dd769133f68582825562882c0f8ebbe850f0fbb8c2216af689291751edf"
    )


@dataclass(frozen=True)
class Breakout(Idea):
    level: float


def attach(plans, data):
    needed = {(p.s, p.t): p for p in plans}
    found = {}
    for s, (a, _) in data.items():
        for h in blocks(a, FOUR):
            for i in range(18, len(h)):
                k = s, int(h[i, 0]) + FOUR
                if k not in needed:
                    continue
                p = needed[k]
                d = p.side
                level = d * max(d * h[i - 18 : i, 2 if d == 1 else 3])
                require(d * (h[i, 4] - level) > 0 and d * (p.entry - level) > 0)
                found[k] = Breakout(**asdict(p), level=level)
    require(len(plans) == len(found))
    return [found[p.s, p.t] for p in plans]


def core(root):
    check()
    data, specs, ranks = load(root / "inputs")
    return attach(subset(data, specs, ranks), data), data, specs


def collect(root, work, dest):
    plans, _, _ = core(root)
    verify(root / "history")
    requests = defaultdict(list)
    for p in plans:
        if p.t < JOIN:
            requests[p.s].append(p.t)
    extra = {}
    with np.load(root / "history/minutes.npz") as src:
        require(set(requests) == set(src.files))
        for s, starts in sorted(requests.items()):
            before = src[s]
            chunks = []
            for folder, lo, hi in [
                ("forward15/y25", START, CUT),
                ("stability14/cache", CUT, JOIN),
            ]:
                file = work / folder / (s + ".npy")
                if not file.exists():
                    continue
                a = np.load(file, mmap_mode="r")
                right = lo
                for t in starts:
                    end = min(t + 3 * DAY + 3 * FOUR, hi)
                    left = max(t, right)
                    if left >= end:
                        continue
                    chunks.append(
                        a[a[:, 0].searchsorted(left) : a[:, 0].searchsorted(end)].copy()
                    )
                    right = end
            all_bars = np.vstack(chunks)
            require(np.all(np.diff(all_bars[:, 0]) >= 60))
            idx = all_bars[:, 0].searchsorted(before[:, 0])
            require(np.array_equal(all_bars[idx], before))
            extra[s] = np.delete(all_bars, idx, axis=0)
    dest.mkdir()
    file = dest / "extension.npz"
    np.savez_compressed(file, **extra)
    (dest / "extension.json").write_text(
        json.dumps(
            {
                "sha": digest(file),
                "names": len(extra),
                "bars": sum(len(v) for v in extra.values()),
            }
        )
    )
    print((dest / "extension.json").read_text())


def minute(root, addon, data):
    p = addon / "extension.npz"
    manifest = json.loads((addon / "extension.json").read_text())
    require(digest(p) == manifest["sha"])
    detailed = {}
    total = 0
    with np.load(root / "history/minutes.npz") as src, np.load(p) as extra:
        require(
            set(src.files) == set(extra.files) and len(src.files) == manifest["names"]
        )
        for s in src.files:
            b = extra[s]
            total += len(b)
            a = np.vstack([src[s], b])
            a = a[a[:, 0].argsort()]
            t, o, h, l, c, v = a.T
            require(
                np.isfinite(a).all()
                and np.diff(t).min() >= 60
                and (t % 60 == 0).all()
                and v.min() >= 0
                and l.min() > 0
                and (l <= np.minimum(o, c)).all()
                and (h >= np.maximum(o, c)).all()
            )
            detailed[s] = a, data[s][1]
    require(total == manifest["bars"])
    return detailed


def universes(root, addon):
    ps, data, specs = core(root)
    verify(root / "history")
    for window, (lo, hi) in PERIODS.items():
        yield window, ps, data, specs, lo, hi, MAIN
    for label, (start, end, _, _) in WINDOWS.items():
        old, rank = archive(root / "history", label, specs)
        lo, hi = day(start), day(end)
        yield (
            label,
            attach(subset(old, specs, rank, lo, hi), old),
            old,
            specs,
            lo,
            hi,
            STANDARD,
        )
    yield "common", ps, data, specs, START, JOIN, STANDARD
    yield "common", ps, minute(root, addon, data), specs, START, JOIN, MINUTE


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
