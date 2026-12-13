"""Pack and validate the disjoint 107 contracts. No private interfaces."""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from trend70_data import JOIN, LAST, check, digest, load
from verify_minute import require
from wave71_rank import DAY

DIRS = (
    "expect16/repeat25",
    "expect16/repeat26",
    "expect16/reserved_cache",
    "forward15/newstocks",
)


def read_tail(archive, s):
    with (archive / (s + ".csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require(
        all(
            r["instId"] == s + "-USDT-SWAP" and int(r["fundingTime"]) % 1000 == 0
            for r in rows
        )
    )
    return np.array(
        sorted((int(r["fundingTime"]) // 1000, float(r["realizedRate"])) for r in rows)
    )


def build(work, archive, have, dest):
    original = json.loads((work / "turn48/source/specs.json").read_text())
    specs = json.loads((work / "turn48/transfer/specs.json").read_text())
    require(len(specs) == 107 and set(specs).isdisjoint(original))
    cached = json.loads(have.read_text())
    dest.mkdir()
    for s, x in sorted(specs.items()):
        a, f = [], []
        for folder in DIRS:
            file = work / folder / (s + ".npz")
            if file.exists():
                with np.load(file) as z:
                    a.append(z["bars"])
                    f.append(z["funding"])
        a, f = np.vstack(a), np.vstack(f)
        dec = np.concatenate(
            [np.load(p) for p in sorted((work / "turn48/raw").glob(s + "_900_*.npy"))]
        )
        require(dec[0, 0] == JOIN - 3600 and np.all(np.diff(dec[:, 0]) == 900))
        require(np.allclose(a[-4:, :5], dec[:4, :5], rtol=1e-9, atol=1e-9))
        a = np.vstack([a, dec[(dec[:, 0] >= JOIN) & (dec[:, 0] < LAST)]])
        if s in cached:
            fees = np.load(cached[s])
        else:
            fees = read_tail(archive, s)
        before = fees[fees[:, 0] < JOIN]
        require(
            len(before) > 0
            and np.array_equal(before[:, 0], f[-len(before) :, 0])
            and np.allclose(before[:, 1], f[-len(before) :, 1], atol=1e-11, rtol=0)
        )
        f = np.vstack([f, fees[(fees[:, 0] >= JOIN) & (fees[:, 0] < LAST)]])
        check(a, f)
        path = dest / (s + ".npz")
        np.savez_compressed(path, bars=a, funding=f)
        x.update(
            sha=digest(path),
            bars=len(a),
            funding=len(f),
            dec_source="cache" if s in cached else "public",
            overlap=len(before),
        )
    (dest / "specs.json").write_text(
        json.dumps(specs, indent=1, sort_keys=True), encoding="utf8"
    )
    print(
        Counter(x["dec_source"] for x in specs.values()),
        [sum(x[k] for x in specs.values()) for k in ("bars", "funding", "overlap")],
    )


def rank(data, specs):
    volumes = defaultdict(list)
    for s, (a, _) in data.items():
        ids = np.flatnonzero((a[:, 0] + 28800) % DAY == 0)
        ids = ids[ids + 95 < len(a)]
        for i in ids[a[ids + 95, 0] - a[ids, 0] == DAY - 900]:
            v = a[i : i + 96, 5].sum()
            if v > 0:
                volumes[int(a[i, 0]) + DAY, specs[s]["market"]].append((-v, s))
    return {
        (s, t): i
        for (t, _), pool in volumes.items()
        for i, (_, s) in enumerate(sorted(pool), 1)
    }


def outside(directory):
    specs = json.loads((directory / "specs.json").read_text())
    require(Counter(x["market"] for x in specs.values()) == {"crypto": 48, "stock": 59})
    expected = {}
    for name in ("reserved", "confirmation", "replication"):
        expected.update(
            json.loads(Path(__file__).with_name(name + ".json").read_text())
        )
    require(set(expected) == set(specs))
    data = {}
    for s, x in specs.items():
        require(
            all(
                x[k] == expected[s][k] and float(x[k]) > 0
                for k in ("ctVal", "tickSz", "minSz", "lotSz")
            )
        )
        require(x["market"] == ("stock" if x["instCategory"] == "3" else "crypto"))
        path = directory / (s + ".npz")
        require(digest(path) == x["sha"])
        with np.load(path) as z:
            a, f = z["bars"], z["funding"]
        require(len(a) == x["bars"] and len(f) == x["funding"])
        check(a, f)
        data[s] = a, f
    return data, specs


POOLS = ("original", "outside", "joint")


def panel(root, additional, pool):
    require(pool in POOLS)
    if pool == "outside":
        data, specs = outside(additional)
    else:
        data, specs, ranks = load(root / "parent/pa71/inputs")
        if pool == "original":
            require(rank(data, specs) == ranks)
            return data, specs, ranks
        d, x = outside(additional)
        require(set(d).isdisjoint(data))
        data.update(d)
        specs.update(x)
    return data, specs, rank(data, specs)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
