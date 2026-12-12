"""Build a portable union of trigger and retest windows from raw caches."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from balance_inputs import metadata
from compare import export, loadcsv
from floor_probe import readplan
from regime_study import layout, replay
from swing_study import cash_cap
from verify_minute import require, same


def build(prev, config, e, f, g, out):
    out.mkdir()
    meta, groups, folders = metadata(config, e, f, g)
    src = prev / "inputs21"
    results = prev / "results21"
    require(meta == json.loads((src / "specs.json").read_text()))
    (out / "specs.json").write_bytes((src / "specs.json").read_bytes())
    score = {r["key"]: r for r in loadcsv(results / "grades.csv") if r["any"] == "1"}
    events = json.loads((results / "events.json").read_text())
    by = defaultdict(list)
    chosen = []
    for row in loadcsv(src / "universe.csv"):
        if row["key"] not in score:
            continue
        require(row["cohort"] == groups[row["symbol"]])
        chosen.append(dict(row, **score[row["key"]]))
        by[int(row["period"]), row["symbol"]].append(row)
    require(len(chosen) == len(score) == 2337)
    export(out / "plans.csv", chosen)
    cache = {}
    count = 0
    for (y, s), rows in sorted(by.items()):
        folder = folders[y, s]
        a = np.load(folder / (s + ".npy"), mmap_mode="r")
        with np.load(folder / (s + ".npz")) as z:
            fees = z["funding"]
        keep = np.zeros(len(a), dtype=bool)
        for row in rows:
            p = readplan(row)
            t = p.end
            same(cash_cap(a, t), row["volume_cap"])
            lo, hi = fees[:, 0].searchsorted([t - 28800, t + 74 * 3600])
            rates = fees[lo:hi]
            end = p.expiry + 60
            for retest in (False, True):
                x = replay(
                    p,
                    row,
                    meta,
                    {s} if row["cohort"] == "D" else set(),
                    a,
                    rates,
                    rule="reserve",
                    retest=retest,
                )
                if not retest:
                    require(x == events.get(p.key))
                if x:
                    if x["missing"]:
                        raise ValueError("missing " + p.key)
                    end = max(end, x["exit_end"])
                    count += int(retest)
            i, j = a[:, 0].searchsorted([t - 900, end])
            if not np.array_equal(a[i:j, 0], np.arange(t - 900, end, 60)):
                raise ValueError("gap " + p.key)
            keep[i:j] = True
        k = str(y) + "_" + s
        cache[k] = np.array(a[keep])
        cache[k + "_rates"] = fees
    np.savez(out / "minutes.npz", **cache)
    print(len(chosen), len(events), count, len(cache) // 2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ["prev", "config", "e", "f", "g", "out"]:
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    build(a.prev, layout(a.config), a.e, a.f, a.g, a.out)
