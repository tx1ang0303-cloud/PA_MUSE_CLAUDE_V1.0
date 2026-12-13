"""Build validation inputs from retained closed market archives. No external requests."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from prepare import compress
from trend70_data import CUT, JOIN, START, day, digest, load
from verify_minute import require
from wave71_rank import DAY, FOUR, screen

WINDOWS = {
    "spring22": (
        "2022-04-01",
        "2022-09-01",
        "long",
        ["2022-0" + str(i) for i in range(3, 9)],
    ),
    "spring23": (
        "2023-02-01",
        "2023-05-01",
        "long",
        ["2023-0" + str(i) for i in range(1, 5)],
    ),
    "summer23": ("2023-08-01", "2023-09-01", "edge25/blocks/summer", []),
    "winter23": ("2023-12-01", "2024-02-01", "edge25/blocks/winter", []),
    "spring24": (
        "2024-02-01",
        "2024-06-01",
        "long",
        ["2024-0" + str(i) for i in range(1, 6)],
    ),
    "autumn24": ("2024-09-01", "2025-01-01", "expect16/fit24", []),
}


def check():
    h = hashlib.sha256(
        Path(__file__)
        .with_name("wave71_followup.txt")
        .read_text(encoding="utf8")
        .encode()
    ).hexdigest()
    require(h == "2f80aa8487e9aa9a5e269001df5837c4661e21391b76ba84073ecd2897683c53")


def old(root, s, src, months):
    if src != "long":
        p = root / src / (s + ".npz")
        if not p.exists():
            return None
        with np.load(p) as z:
            return z["bars"], z["funding"]
    paths = [root / "turn61/long" / (s + "_" + k) for k in months]
    if not all(p.with_suffix(".npy").exists() for p in paths):
        return None
    bars = [compress(np.load(p.with_suffix(".npy"))) for p in paths]
    rates = [np.load(str(p) + "_fees.npy") for p in paths]
    return np.vstack(bars), np.vstack(rates)


def valid(a, f, hi):
    t, o, h, l, c, v = a.T
    return bool(
        len(f) > 0
        and np.isfinite(a).all()
        and np.isfinite(f).all()
        and (np.diff(t) > 0).all()
        and t[-1] + 900 == hi
        and (t % 900 == 0).all()
        and (h >= np.maximum(o, c)).all()
        and (l <= np.minimum(o, c)).all()
        and l.min() > 0
        and v.min() >= 0
        and np.diff(f[:, 0]).min() > 0
        and (f[:, 0] % 900 == 0).all()
        and max(np.diff(np.r_[t[0], f[:, 0], hi])) <= 28800
        and f[-1, 0] < hi
    )


def build(root, folder, dest):
    check()
    data, specs, ranks = load(folder)
    dest.mkdir()
    plans = screen(data, specs, ranks)
    for label, (_, end, src, months) in WINDOWS.items():
        package = {}
        for s, x in specs.items():
            if x["market"] != "crypto":
                continue
            result = old(root, s, src, months)
            if result is None:
                continue
            a, f = result
            if not valid(a, f, day(end)):
                print("incomplete", label, s, flush=True)
                continue
            package[s] = a
            package[s + "_rates"] = f
        print(label, len(package) // 2, flush=True)
        np.savez_compressed(dest / (label + ".npz"), **package)
    requests = defaultdict(list)
    for p in plans:
        if p.t < JOIN and p.kind == "B":
            requests[p.s].append(p.t)
    output = {}
    for s, starts in sorted(requests.items()):
        chunks = []
        for path, lo, hi in [
            ("forward15/y25", START, CUT),
            ("stability14/cache", CUT, JOIN),
        ]:
            file = root / path / (s + ".npy")
            if not file.exists():
                continue
            a = np.load(file, mmap_mode="r")
            right = lo
            for t in starts:
                end = min(hi, t + 2 * FOUR + DAY + FOUR)
                left = max(right, t)
                if left >= end:
                    continue
                chunks.append(
                    a[a[:, 0].searchsorted(left) : a[:, 0].searchsorted(end)].copy()
                )
                right = end
        output[s] = np.vstack(chunks)
        require(np.diff(output[s][:, 0]).min() >= 60)
    print("minutes", len(output), sum(len(a) for a in output.values()), flush=True)
    np.savez_compressed(dest / "minutes.npz", **output)
    (dest / "manifest.json").write_text(
        json.dumps({p.name: digest(p) for p in sorted(dest.glob("*.npz"))}, indent=1)
    )


def verify(dest):
    check()
    manifest = json.loads((dest / "manifest.json").read_text())
    require(set(manifest) == {s + ".npz" for s in list(WINDOWS) + ["minutes"]})
    for name, h in manifest.items():
        require(digest(dest / name) == h)


def archive(dest, label, specs):
    data = {}
    volumes = defaultdict(list)
    ranks = {}
    with np.load(dest / (label + ".npz")) as z:
        for s in z.files:
            if s.endswith("_rates"):
                continue
            a, f = z[s], z[s + "_rates"]
            require(
                valid(a, f, day(WINDOWS[label][1])) and specs[s]["market"] == "crypto"
            )
            data[s] = (a, f)
            ids = np.flatnonzero((a[:, 0] + 28800) % DAY == 0)
            for i in ids[ids + 95 < len(a)]:
                dt = int(a[i, 0]) + DAY
                if a[i + 95, 0] + 900 == dt:
                    v = a[i : i + 96, 5].sum()
                    if v > 0:
                        volumes[dt].append((-v, s))
    for dt, pool in volumes.items():
        for i, (_, s) in enumerate(sorted(pool), 1):
            ranks[s, dt] = i
    return data, ranks


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
