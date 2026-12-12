"""Independent ledger reconstruction and historical-prefix checks. Raises on discrepancies."""

import argparse
import json
import math
from collections import defaultdict
from decimal import Decimal
from itertools import groupby
from pathlib import Path

import numpy as np

from archive import HERE, utc
from compare import loadcsv
from prepare import universe
from safety import group
from waves import signals


def require(ok):
    if not ok:
        raise ValueError("audit invariant failed")


def same(a, b):
    require(math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-10))


def audit(folder, label, info, specs):
    rows = loadcsv(folder / (label + ".csv"))
    decisions = loadcsv(folder / (label + "_decisions.csv"))
    bykey = {r["key"]: r for r in rows}
    require(len(bykey) == len(rows) == info["account"]["fills"])
    require(
        len(decisions)
        == len({r["key"] for r in decisions})
        == info["account"]["reserved"]
    )
    require(set(bykey) == {r["key"] for r in decisions if int(r["filled"]) == 1})
    active = {}
    peak = 0
    capital = 500.0
    last = 0
    for t, d in groupby(decisions, lambda r: int(r["signal"])):
        require(t > last)
        last = t
        for key, (deadline, symbol, pnl, risk, margin) in list(active.items()):
            if deadline <= t:
                del active[key]
                capital += pnl
        for x in d:
            key = x["key"]
            sym = x["symbol"]
            same(x["capital"], capital)
            qty = Decimal(x["qty"])
            spec = specs[sym]
            require(
                qty / 2 >= Decimal(spec["minSz"])
                and qty / 2 % Decimal(spec["lotSz"]) == 0
            )
            risk, margin = float(x["risk"]), float(x["margin"])
            require(
                0 < risk <= capital * 0.0025 + 1e-9
                and 0 < margin <= capital * 0.18 + 1e-9
            )
            deadline = t + 900
            pnl = 0.0
            if key in bykey:
                e = bykey[key]
                deadline = int(e["exit_end"])
                require(
                    t <= int(e["entry_time"]) < t + 900
                    and int(e["entry_time"]) < deadline
                )
                require(
                    int(e["side"]) * (float(e["stop"]) - float(e["initial_stop"])) >= 0
                )
                same(
                    e["net_r"],
                    float(e["gross_r"]) - float(e["cost_r"]) - float(e["carry_r"]),
                )
                same(e["stress_r"], float(e["net_r"]) - float(e["cost_r"]))
                same(risk, float(qty * Decimal(spec["ctVal"])) * float(e["unit"]))
                pnl = float(e["net"])
                same(pnl, risk * float(e["net_r"]))
                same(e["stress"], risk * float(e["stress_r"]))
            active[key] = (deadline, sym, pnl, risk, margin)
        peak = max(peak, len(active))
        require(
            len(active) <= 5
            and len(set(group(r[1]) for r in active.values())) == len(active)
        )
        require(sum(r[3] for r in active.values()) <= capital * 0.0125 + 1e-8)
        require(sum(r[4] for r in active.values()) <= capital * 0.90 + 1e-8)
    capital += sum(r[2] for r in active.values())
    same(capital, 500 + info["sections"]["total"]["net"])
    same(peak, info["account"]["peak_slots"])
    if "swaps" in info["account"] and info["account"]["swaps"]:
        swaps = loadcsv(folder / (label + "_changes.csv"))
        require(len(swaps) == info["account"]["swaps"])
        for e in swaps:
            require(int(e["strong"]) > int(e["weak"]) and e["old"] not in bykey)
            if label.endswith("_bounded"):
                require(
                    float(e["new_risk"]) <= float(e["old_risk"])
                    and float(e["new_margin"]) <= float(e["old_margin"])
                )
    return dict(
        decisions=len(decisions), trades=len(rows), peak=peak, settled=round(capital, 8)
    )


def verify(cache, folder):
    specs = json.loads((HERE / "products.json").read_text())
    data = json.loads((folder / "results.json").read_text())
    report = {
        name: audit(folder, name, x, specs)
        for name, x in data.items()
        if "account" in x
    }
    require(len(report) >= 6)
    plans = defaultdict(list)
    for x in loadcsv(folder / "new_plans.csv"):
        plans[x["symbol"]].append(x)
    checks = 0
    for sym, (_, market) in universe().items():
        with np.load(cache / (sym + ".npz")) as f:
            raw = f["bars"]
        for cut in ["2026-06-01", "2026-09-01", "2026-11-01"]:
            t = utc(cut) // 1000
            earlier = signals(raw[raw[:, 0] < t], sym, market, specs[sym])
            reference = [r for r in plans[sym] if int(r["end"]) <= t]
            require(len(reference) == len(earlier))
            for (p, h), r in zip(earlier, reference):
                require(p.key == r["key"])
                for attr in (
                    "entry",
                    "stop",
                    "target",
                    "known_at",
                    "wave_start",
                    "extreme_end",
                ):
                    same(getattr(p, attr), r[attr])
                same(h, r["half"])
            checks += 1
    return {"ledgers": report, "prefixes": checks}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cache", type=Path)
    a.add_argument("folder", type=Path)
    x = a.parse_args()
    print(json.dumps(verify(x.cache, x.folder), indent=1))
