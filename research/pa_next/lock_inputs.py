"""Extend only the 2025 PA27 panel. Existing breadth votes and all prior rows are preserved."""

import json
from pathlib import Path

import numpy as np

from channel import period
from compare import export, loadcsv
from edge_inputs import window
from liquid_study import limit
from lock_sources import universe
from payoff_study import ranking
from second_entry import COLUMNS, scan
from verify_minute import require


def build(prior, cache, out):
    out.mkdir()
    more = universe(prior)
    cat = loadcsv(prior / "catalog.csv")
    rows = loadcsv(prior / "plans.csv")
    count = len(rows)
    votes = {
        int(v["stamp"]): v["state"]
        for v in loadcsv(prior / "breadth.csv")
        if v["market"] == "crypto"
    }
    with np.load(prior / "frames.npz") as z:
        frames = dict(z)
    with np.load(prior / "minutes.npz") as z:
        minutes = dict(z)
    coverage = json.loads((cache / "coverage.json").read_text())
    require(sorted(more) == [r["symbol"] for r in coverage])
    for item in coverage:
        if "excluded" in item:
            continue
        s = item["symbol"]
        key = "2025_" + s
        require(key not in frames)
        cat.append(
            dict(period="2025", symbol=s, market="crypto", reserved="1", cohort="added")
        )
        with np.load(cache / (s + ".npz")) as z:
            b = period(z["bars"], False)[COLUMNS].to_numpy(dtype=float)
            f = z["funding"]
        frames[key] = b
        a = np.load(cache / (s + ".npy"), mmap_mode="r")
        keep = np.zeros(len(a), bool)
        for r in scan(b, s, "crypto", more[s], 2025):
            t = r["end"]
            cap = limit(a, t)
            r.update(reserved=1, cohort="added", volume_cap=cap, state=votes.get(t, ""))
            i, j = window(a, ranking(r, "floor"), cap)
            keep[i:j] = True
            rows.append(r)
        if keep.any():
            minutes[key] = np.array(a[keep])
            minutes[key + "_rates"] = f
    rows.sort(key=lambda x: (int(x["end"]), x["symbol"]))
    require(
        len(rows)
        == len(set(r["key"] for r in rows))
        == len(set((int(r["end"]), r["symbol"]) for r in rows))
    )
    for name in ("breadth.csv", "specs.json"):
        (out / name).write_bytes((prior / name).read_bytes())
    (out / "coverage.json").write_bytes((cache / "coverage.json").read_bytes())
    export(out / "plans.csv", rows)
    export(out / "catalog.csv", cat)
    np.savez(out / "frames.npz", **frames)
    np.savez(out / "minutes.npz", **minutes)
    print("added signals", len(rows) - count, "total", len(rows), flush=True)


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
