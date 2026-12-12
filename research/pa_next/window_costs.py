"""Account sensitivity at realized stressed costs, preserving the same signal and stop rules."""

import argparse
import json
import math
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from statistics import median

from compare import export, loadcsv
from payoff_study import prepare
from verify_minute import require, same
from window_account import run
from window_order import CLOCKS, Pending
from window_study import members, population


def concentration(rows):
    wins = [r["net"] for r in rows if r["net"] > 0]
    losses = [r["net"] for r in rows if r["net"] < 0]
    net = math.fsum(r["net"] for r in rows)
    best = max(rows, key=lambda r: r["net"], default=None)
    pick = best if wins else None
    return dict(
        n=len(rows),
        net=net,
        wins=len(wins),
        gains=math.fsum(wins),
        losses=len(losses),
        debit=math.fsum(losses),
        excluding_best=net - (pick["net"] if pick else 0.0),
        best=pick["key"] if pick else None,
        first=sum(r["first"] > 0 for r in rows),
        first_loss=sum(r["first"] > 0 and r["net"] < 0 for r in rows),
        median=median(r["net"] for r in rows) if rows else None,
    )


def matched(rows, fee):
    adjusted = [
        dict(e, net=e["net"] - (fee - 7) / 7 * e["cost_r"] * e["risk"]) for e in rows
    ]
    return [
        concentration(
            [e for e in adjusted if (e["entry_time"] - e["signal"] >= 900) == late]
        )
        for late in (False, True)
    ]


def check(t, d, h, meta, fee):
    trades = {e["key"]: e for e in t}
    history = {r["key"]: r for r in h}
    pending = {}
    cash = 500.0
    for stamp, orders in groupby(d, key=lambda r: r["signal"]):
        for k, expiry in list(pending.items()):
            if expiry <= stamp:
                del pending[k]
                cash += trades[k]["net"] if k in trades else 0.0
        for r in orders:
            same(cash, r["capital"])
            k = r["key"]
            pending[k] = history[k]["until"]
            e = trades.get(k)
            require(bool(e) == bool(r["filled"]))
            if e:
                units = e["qty"] * float(meta[e["symbol"]]["ctVal"])
                exit_value = (
                    (e["half"] + e["final_px"]) / 2 if e["first"] else e["final_px"]
                )
                fv = units * (e["entry"] + exit_value) * fee / 10000
                paid = e["carry_r"] * e["risk"]
                same(
                    e["net"], units * e["side"] * (exit_value - e["entry"]) - fv - paid
                )
                require(e["qty"] <= r["qty"] and e["risk"] <= r["risk"])
        require(len(pending) <= 5)
    same(
        cash + math.fsum(trades[k]["net"] for k in pending if k in trades),
        500 + math.fsum(e["net"] for e in t),
    )


def study(src, out, dest):
    dest.mkdir()
    rows = loadcsv(src / "plans.csv")
    results = json.loads((out / "results.json").read_text())
    meta = json.loads((src / "specs.json").read_text())
    events = json.loads((out / "events.json").read_text())
    bank = {
        (mode, bp): {
            k: dict(e, net_r=e["net_r"] - (bp - 7) / 7 * e["cost_r"])
            for k, e in data.items()
        }
        for mode, data in events.items()
        for bp in (7, 14, 19)
    }
    pending = {
        c: {
            r["key"]: Pending(
                r["reason"],
                int(r["release"]),
                float(r["cap"]),
                int(r["renewals"]),
                int(r["hit"]),
                int(r["adverse"]),
            )
            for r in loadcsv(out / (c + "_pending.csv"))
        }
        for c in CLOCKS
    }

    @lru_cache(maxsize=None)
    def allocation(case, mode):
        return prepare(members(population(rows, case), mode), "floor")

    data = {}
    fills = []
    for name, info in results.items():
        case, mode, clock, *suffix = name.split("_")
        seq, caps, guards = allocation(case, mode)
        record = {}
        for bp in (7, 14, 19):
            t, d, h, c = run(
                seq,
                meta,
                caps,
                guards,
                pending[clock],
                bank["green" if mode == "green" else "reserve", bp],
                shock=bool(suffix),
            )
            check(t, d, h, meta, bp)
            by = {e["key"]: e for e in t}
            if bp == 7:
                orig = by
                saved = loadcsv(out / (name + ".csv"))
                require(len(t) == len(saved))
                for a, b in zip(saved, t, strict=True):
                    require(a["key"] == b["key"])
                    for k in ("net", "qty", "risk", "capital"):
                        same(a[k], b[k])
            view = concentration(t)
            short, long = matched(list(orig.values()), bp)
            prior = info["sections"]["total"][
                {7: "net", 14: "stress", 19: "extra_cost"}[bp]
            ]
            same(short["net"] + long["net"], prior)
            view.update(
                fixed=prior,
                early=short,
                late=long,
                switched=len(by.keys() ^ orig.keys()),
                resized=sum(
                    orig[k]["qty"] != by[k]["qty"] for k in by.keys() & orig.keys()
                ),
                slots=c["peak_slots"],
            )
            record[str(bp)] = view
            if bp != 7:
                fills.extend(
                    dict(
                        account=name,
                        bp=bp,
                        key=e["key"],
                        capital=e["capital"],
                        qty=e["qty"],
                        net=e["net"],
                    )
                    for e in t
                )
        data[name] = record
    export(dest / "repriced.csv", fills)
    (dest / "costs.json").write_text(json.dumps(data, allow_nan=False))
    print(len(data), len(fills))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("inputs", "accounts", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    study(a.inputs, a.accounts, a.out)
