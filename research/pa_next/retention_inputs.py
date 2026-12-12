"""F-only public inputs. The original 19 tape is used read-only."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from archive import HERE, utc
from breadth import Context
from compare import export, loadcsv
from floor_probe import readplan
from payoff_inputs import grade_e
from regime_study import replay
from stage_study import specs
from swing_study import cash_cap
from verify_minute import require, same


def build(training, history, raw, out):
    out.mkdir()
    extra = json.loads((HERE / "cohort_f.json").read_text())
    older = (
        set(specs())
        | set(json.loads((HERE / "final_holdout.json").read_text()))
        | set(json.loads((HERE / "cohort_e.json").read_text()))
    )
    require(len(extra) == 62 and len(older) == 341 and not older.intersection(extra))
    checks = json.loads((raw / "checks.json").read_text())
    require(len(checks) == len(extra) and {r["symbol"] for r in checks} == set(extra))
    for row in checks:
        s = row["symbol"]
        require(
            abs(
                max(utc("2026-01-01") // 1000, int(extra[s]["listTime"]) // 1000)
                - row["first"]
            )
            <= 60
        )
        require(row["last"] + 60 == utc("2026-12-01") // 1000)
    admitted = grade_e(
        SimpleNamespace(dest=training), extra, raw, out, report="f_scored.csv"
    )
    lookup = {}
    for b in loadcsv(history / "breadth.csv"):
        v = Context(
            **{k: v if k == "market" else int(v) for k, v in b.items() if k != "state"}
        )
        lookup[v.stamp, v.market] = v.state()
    bysym = defaultdict(list)
    plans = []
    for r in sorted(admitted, key=lambda r: (int(r["end"]), r["symbol"])):
        p = readplan(r)
        require(p.symbol in extra and int(r["reserved"]) == 1)
        plans.append(
            dict(
                asdict(p),
                partial=r["partial"],
                edge=r["edge"],
                family=r["family"],
                reserved=1,
                volume_cap=r["volume_cap"],
                period="2026",
                cohort="F",
                state=lookup.get((p.end, p.market)),
            )
        )
        bysym[p.symbol].append(plans[-1])
    export(out / "plans.csv", plans)
    arrays = {}
    for s, items in bysym.items():
        a = np.load(raw / (s + ".npy"), mmap_mode="r")
        with np.load(raw / (s + ".npz")) as z:
            f = z["funding"]
        mask = np.zeros(len(a), dtype=bool)
        for r in items:
            p = readplan(r)
            same(cash_cap(a, p.end), r["volume_cap"])
            e = replay(p, r, extra, set(), a, f)
            # New exits can only tighten, never exceed the reference exit time.
            end = e["exit_end"] if e else p.expiry + 60
            i, j = a[:, 0].searchsorted([p.end - 900, end])
            require(np.array_equal(a[i:j, 0], np.arange(p.end - 900, end, 60)))
            mask[i:j] = True
        arrays["2026_" + s] = np.array(a[mask])
        arrays["2026_" + s + "_rates"] = f
    np.savez(out / "minutes.npz", **arrays)
    (out / "specs.json").write_text(json.dumps(extra, sort_keys=True, indent=1))
    print(
        "F ready",
        len(plans),
        len(bysym),
        sum(len(a) for k, a in arrays.items() if not k.endswith("_rates")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ["training", "history", "raw", "out"]:
        parser.add_argument(flag, type=Path)
    a = parser.parse_args()
    build(a.training, a.history, a.raw, a.out)
