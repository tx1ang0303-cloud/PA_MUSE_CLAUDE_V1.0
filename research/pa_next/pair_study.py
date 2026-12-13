"""Standalone and legacy-capped five-slot simulations; split effects from allocation."""

import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from analog_study import account
from attempt_run import inventory
from balance_study import StudyTape
from chain_check import verify_positions
from chain_study import iso
from compare import export, loadcsv
from context_checks import realized
from opening_paths import read
from opening_study import MONTHS, POOLS, Accounts, horizons
from pair_paths import ARMS, FEES, manifest
from pair_side import VETO, forecast, inputs_for_gate
from protect_review import ledger
from protect_study import TRACES, group, matched
from recent_inputs import END, SHIFT
from recent_replay import interval
from slice_study import inputs
from verify_minute import require, same


def effects(old, new):
    orders, fills = old
    curr, now = new
    return {
        "added_orders": len(curr.keys() - orders.keys()),
        "raised_orders": sum(curr[k] > orders[k] for k in curr.keys() & orders.keys()),
        "added": len(now.keys() - fills.keys()),
        "larger": sum(now[k][0] > fills[k][0] for k in now.keys() & fills.keys()),
        "worse": sum(
            net < min(0.0, fills.get(k, (0, 0))[1]) - 1e-8
            for k, (_, net) in now.items()
        ),
        "reduced": sum(
            net > fills[k][1] + 1e-8 and fills[k][1] < 0
            for k, (_, net) in now.items()
            if k in fills
        ),
    }


def named(x, d):
    return {x + "_" + k: v for k, v in d.items()}


class Trial:
    def __init__(self, tag, book, start, history, output):
        self.tag = tag
        self.capped = Accounts(tag, book, start)
        self.first = start
        self.history = history
        self.out = output

    def __call__(self, db, tape, v, bp, start):
        mode = self.tag["mode"]
        variant = self.tag["variant"]
        run = self.capped if mode == "capped" else account
        result = run(db, tape, v, bp, start)
        fills, orders, _, counts, money, cash = result
        archive = (
            {r["key"]: r["qty"] for r in orders},
            {x["key"]: (x["qty"], x["net"]) for x in fills},
        )
        require(len(archive[0]) == len(orders) and len(archive[1]) == len(fills))
        index = (mode, variant, start)
        self.history[index] = archive
        changes = {}
        for name, key in (
            ("union", (mode, "union", start)),
            ("sync", (mode, "sync", start)),
            ("legacy", ("capped", "sync", start)),
            ("floor", (mode, "pair_floor", start)),
        ):
            row = effects(self.history.get(key, archive), archive)
            changes.update(
                named(name, row if key in self.history else dict.fromkeys(row))
            )
        t, nav, peaks, risk = verify_positions(
            fills, v.entries, tape, db.series, bp, cash, bounds=(start, END)
        )
        pnl = fsum(x["net"] for x in fills)
        stress = fsum(realized(v.entries[x["key"]], bp) * x["risk"] for x in fills)
        self.out["starts"].append(
            dict(
                **self.tag,
                start=iso(start),
                n=len(fills),
                net=pnl,
                orders=len(orders),
                first_loss=sum(bool(x["first"]) and x["net"] < 0 for x in fills),
                stress=stress,
                slots=counts["peak_slots"],
                **money,
                **risk,
                nav_back=float(nav.max() - nav[-1]),
                giveback=fsum(max(0.0, y["peak"] - max(0.0, y["net"])) for y in peaks),
                **changes,
            )
        )
        if bp == 14 and self.tag["sample"] != "recent":
            self.out["periods"].extend(horizons(self.tag, start, db, fills, v, tape))
            if start == self.first:
                months = [m for m in MONTHS if start <= m <= END]
                for left, right in itertools.pairwise(months):
                    opening = nav[t <= left][-1]
                    closing = nav[t <= right][-1]
                    self.out["continuous"].append(
                        dict(
                            **self.tag,
                            start=iso(left),
                            end=iso(right),
                            n=sum(left <= x["entry_time"] < right for x in fills),
                            net=closing - opening,
                            pct=(closing / opening - 1) * 100,
                        )
                    )
        return result


def sample(src, root, paths, dest, origins, pool):
    dest.mkdir()
    db = read(root)
    bank = json.loads((paths / "paths51.json").read_text())
    rows = {r["key"]: r for r in loadcsv(root / "evidence.csv")}
    starts = [SHIFT] if pool == "recent" else origins
    seq = [
        p
        for k, p in db.plans.items()
        if p.end >= starts[0]
        and (int(db.table[k]["rank"]) > 12) == (pool == "reserve")
        and int(rows[k]["positive"])
    ]
    states = loadcsv(dest.parent / "side.csv")
    for v in VETO:
        bank[v] = bank["pair_floor"]
    keep = {
        v: {r["key"] for r in states if r["variant"] == v and int(r["admit"])}
        for v in VETO
    }
    tables = {
        name: []
        for name in (
            "starts",
            "accounts",
            "periods",
            "continuous",
            "trades",
            "paired",
            "weeks",
        )
    }
    bounds = (starts[0], END)
    with StudyTape(src) as tape:
        for fee in FEES:
            history, book, baseweek = {}, {}, {}
            for mode in ("capped", "solo"):
                for variant in (*ARMS, *VETO):
                    tag = {"mode": mode, "variant": variant, "sample": pool, "fee": fee}
                    v = SimpleNamespace(
                        seq=[
                            p
                            for p in seq
                            if variant not in keep or p.key in keep[variant]
                        ],
                        pending=db.pending,
                        rank=None,
                        entries={
                            p.key: bank[variant][p.key]
                            for p in seq
                            if p.key in bank[variant]
                        },
                    )
                    runner = Trial(tag, book, starts[0], history, tables)
                    total, w, tx, *_ = group(
                        tape, db, v, fee, bounds, starts, "base", {}, run_account=runner
                    )
                    same(total["net"], w.sum())
                    if variant == "sync":
                        reference = tx
                    baseweek[mode, variant] = w
                    for i, val in enumerate(w):
                        tables["weeks"].append(dict(**tag, idx=i, net=val))
                    for x in tx:
                        e = v.entries[x["key"]]
                        ledger(dict(x, trial="runner_cap", fee=fee), tape, db)
                        same(x["net"], realized(e, fee, False) * x["risk"])
                        tables["trades"].append(
                            dict(
                                **tag,
                                **x,
                                arm=e.get("slice_arm", 0),
                                partial=e.get("slice_time", 0),
                                stress=realized(e, fee) * x["risk"],
                            )
                        )
                    more = {}
                    if variant not in ("union", "sync"):
                        pairs = matched(tape, db, v, reference, fee, bounds)
                        for r in pairs:
                            r["eligible"] = int(
                                variant not in keep or r["key"] in keep[variant]
                            )
                            if not r["eligible"]:
                                r.update(
                                    net=0.0,
                                    delta=-r["original"],
                                    peak=0.0,
                                    lost_more=0,
                                    green_loss=0,
                                    new_end=0,
                                    new_second=0,
                                    new_first=0,
                                    net_slip=0.0,
                                    **dict.fromkeys(TRACES, 0),
                                )
                        for x in pairs:
                            tables["paired"].append(dict(**tag, **x))
                        more = {
                            "fixed": fsum(x["net"] for x in pairs),
                            "fixed_worse": sum(x["lost_more"] for x in pairs),
                            "improved": fsum(max(0.0, x["delta"]) for x in pairs),
                            "forfeited": fsum(min(0.0, x["delta"]) for x in pairs),
                        }
                        for name, typ, ref in (
                            ("union", mode, "union"),
                            ("sync", mode, "sync"),
                            ("legacy", "capped", "sync"),
                            ("floor", mode, "pair_floor"),
                        ):
                            more[name + "_lower"] = interval(w - baseweek[typ, ref])[
                                "lower"
                            ]
                    else:
                        more = {
                            k: None
                            for k in (
                                "fixed",
                                "fixed_worse",
                                "improved",
                                "forfeited",
                                "union_lower",
                                "sync_lower",
                                "legacy_lower",
                                "floor_lower",
                            )
                        }
                    tables["accounts"].append(dict(**tag, **total, **more))
    for name, rows in tables.items():
        if rows:
            export(dest / (name + ".csv"), rows)
    print(dest, flush=True)


def run(root, paths, dest, expected=None):
    manifest()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ProcessPoolExecutor(max_workers=5) as workers,
    ):
        jobs = []
        training = inputs_for_gate(root, paths)
        for panel, src, prior, out, origins in inputs(root, dest, Path(temp)):
            out.mkdir()
            forecast(prior, training, out)
            jobs.extend(
                workers.submit(sample, src, prior, paths / panel, out / n, origins, n)
                for n in reversed(POOLS)
            )
        for job in jobs:
            job.result()
    if expected:
        require(inventory(dest) == inventory(expected))
        print("Equivalent accounts")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit("pair_study.py PA48 PATHS DEST [EXPECTED]")
    run(*map(Path, sys.argv[1:]))
