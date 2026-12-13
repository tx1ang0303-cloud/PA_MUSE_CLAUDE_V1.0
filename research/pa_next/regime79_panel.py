"""Offline calendar slices. No selection on trades or P&L."""

import json
import sys
from pathlib import Path

import numpy as np

from entry78_run import panels as prior
from floor72_run import STANDARD
from regime79_signal import check
from trend70_data import day, digest
from value75_panel import panel, rank
from value75_signals import build
from verify_minute import require
from wave71_history import old, valid
from wave71_rank import DAY

MONTHS = ("2022-03", "2022-11", "2023-01", "2023-07", "2024-07", "2025-01")


def bounds(m):
    y, n = map(int, m.split("-"))
    return day(m + "-01"), day(f"{y:04d}-{n + 1:02d}-01")


def make(root, additional, hist, dest):
    check()
    dest.mkdir()
    data, specs, _ = panel(root, additional, "joint")
    meta = {}
    for m in MONTHS:
        start, hi = bounds(m)
        package = {}
        for s, x in sorted(specs.items()):
            if x["market"] != "crypto":
                continue
            if m == "2025-01":
                a, f = data[s]
                a = a[(a[:, 0] >= start) & (a[:, 0] < hi)]
                f = f[(f[:, 0] >= start) & (f[:, 0] < hi)]
            else:
                pair = old(hist, s, "long", [m])
                if pair is None:
                    continue
                a, f = pair
            if len(a) == 0 or a[0, 0] != start or len(f) < 2 or not valid(a, f, hi):
                continue
            package[s], package[s + "_rates"] = a, f
        path = dest / (m + ".npz")
        np.savez_compressed(path, **package)
        meta[m] = {
            "names": len(package) // 2,
            "sha256": digest(path),
            "begin": start,
            "score_from": start + 21 * DAY,
            "end_exclusive": hi,
        }
        print(m, meta[m]["names"], flush=True)
    (dest / "sources.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


def tails(fresh, specs):
    meta = json.loads((fresh / "sources.json").read_text(encoding="utf8"))
    require(tuple(meta) == MONTHS)
    for m in MONTHS:
        start, hi = bounds(m)
        lo = start + 21 * DAY
        path = fresh / (m + ".npz")
        require(
            meta[m]
            == {
                "names": meta[m]["names"],
                "sha256": digest(path),
                "begin": start,
                "score_from": lo,
                "end_exclusive": hi,
            }
        )
        with np.load(path, allow_pickle=False) as z:
            d = {
                s: (z[s], z[s + "_rates"]) for s in z.files if not s.endswith("_rates")
            }
            require(len(z.files) == len(d) * 2 and len(d) == meta[m]["names"] > 0)
        for s, (a, f) in d.items():
            require(
                specs[s]["market"] == "crypto"
                and a[0, 0] == start
                and valid(a, f, hi)
                and f[0, 0] >= start
            )
        yield (
            "tail_" + m,
            build(d, specs, rank(d, specs), lo, hi),
            d,
            d,
            specs,
            lo,
            hi,
            STANDARD,
        )


def panels(root, additional, fresh, sample):
    for row in prior(root, additional, sample):
        yield row
    if sample == "joint":
        yield from tails(fresh, row[4])


if __name__ == "__main__":
    make(*map(Path, sys.argv[1:]))
