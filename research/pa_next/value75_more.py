"""Post-hoc complement and earlier disjoint archives. No changes to the original definitions."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from swing74_data import EXTRA
from trend70_data import day, digest
from value75_panel import outside, rank
from value75_signals import ARMS as ORIGINAL
from verify_minute import require
from wave71_history import WINDOWS, old, valid

ARMS = ORIGINAL + ("drive", "split")


def check():
    p = Path(__file__).with_name("value75_addendum.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "eccf205939a1e43ae62c9a8a9338728e22c64f52a19f5e4e1f2abbdb9b481546"
    )


def keep(p, arm):
    if arm == "drive":
        return not p.wave
    if arm == "split":
        return p.m == "stock" or not p.wave
    return p.keep(arm)


def dates():
    return {
        **WINDOWS,
        **{k: (q + "-01", r + "-01", "long", [p, q]) for k, (p, q, r) in EXTRA.items()},
    }


def collect(work, additional):
    check()
    _, specs = outside(additional)
    folder = additional / "early"
    folder.mkdir()
    manifest = {}
    for name, (first, end, src, months) in dates().items():
        d = {}
        for s, x in sorted(specs.items()):
            if x["market"] != "crypto":
                continue
            batch = old(work, s, src, months)
            if batch is None:
                continue
            a, f = batch
            if not valid(a, f, day(end)):
                continue
            d[s], d[s + "_rates"] = a, f
        print(name, len(d) // 2, flush=True)
        if len(d) < 16:
            continue
        file = folder / (name + ".npz")
        np.savez_compressed(file, **d)
        manifest[name] = [digest(file), len(d) // 2]
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))


def archives(additional, specs):
    folder = additional / "early"
    manifest = json.loads((folder / "manifest.json").read_text())
    require(set(manifest) == set(dates()) - {"spring22", "autumn24"})
    for name, (sha, n) in manifest.items():
        start, end, *_ = dates()[name]
        lo, hi = day(start), day(end)
        file = folder / (name + ".npz")
        require(digest(file) == sha)
        data = {}
        with np.load(file) as z:
            for s in z.files:
                if s.endswith("_rates"):
                    continue
                a, f = z[s], z[s + "_rates"]
                require(specs[s]["market"] == "crypto" and valid(a, f, hi))
                data[s] = a, f
        require(len(data) == n and n >= 8)
        yield name, data, rank(data, specs), lo, hi


if __name__ == "__main__":
    collect(*map(Path, sys.argv[1:]))
