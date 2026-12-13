"""PA52. Same exits, two account ledgers, fixed-quantity and reallocated comparisons."""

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
from legs_inputs import rates
from opening_paths import read
from opening_study import POOLS
from pair_study import effects
from probe_archive import BOUND, RIGHT
from probe_history import create
from probe_signal import FILTERS, feature_rows, protocol
from protect_review import ledger
from protect_study import group
from recent_inputs import END, SHIFT
from recent_replay import interval
from regime_study import replay
from slice_guard import Reference
from slice_study import inputs
from verify_minute import require, same

ARMS = ("union", "sync", "pair_floor")
COSTS = (14, 7, 19)


def earlier_paths(src, db, dest):
    lookup = {v: {} for v in ARMS}
    with StudyTape(src) as tape:
        for k, old in db.events["runner"].items():
            p = db.plans[k]
            a, f = tape.prices("range", p.symbol)
            guard = Reference(k)
            for v in ARMS:
                event = replay(
                    p,
                    db.table[k],
                    tape.meta,
                    set(),
                    a,
                    rates(f, p.end),
                    rule="reserve",
                    overlay="staged",
                    not_before=p.end,
                    wait_minutes=15,
                    take_bounce=True,
                    trial={"union": "runner", "sync": "slice_sync"}.get(v, v),
                    trace=guard,
                )
                if v == "union":
                    require(event == old)
                require(
                    event
                    and not event["missing"]
                    and event["exit_end"] <= old["exit_end"] <= RIGHT
                )
                lookup[v][k] = event
    (dest / "paths51.json").write_text(
        json.dumps(lookup, sort_keys=True, allow_nan=False, default=lambda x: x.item())
    )


def build(src, folder, dest, early=False):
    dest.mkdir()
    if early:
        create(src, dest / "prior")
        folder = dest / "prior"
    db = read(folder)
    positive = set()
    if not early:
        evidence = loadcsv(folder / "evidence.csv")
        require(
            len(evidence) == len(db.plans)
            and set(db.plans) == {x["key"] for x in evidence}
        )
        positive = {r["key"] for r in evidence if int(r["positive"])}
    with StudyTape(src) as tape:
        rows = feature_rows(tape, db, positive)
    export(dest / "signals52.csv", rows)
    if early:
        earlier_paths(src, db, dest)


def windows(t, nav, trades, tag, months, i):
    for length in (1, 3):
        if i + length >= len(months):
            continue
        a, b = months[i], months[i + length]
        part = [x for x in trades if x["entry_time"] < b]
        net = float(nav[t <= b][-1] - 500)
        if all(x["exit_end"] <= b for x in part):
            same(net, fsum(x["net"] for x in part))
        yield dict(**tag, start=iso(a), end=iso(b), months=length, n=len(part), net=net)


class Trace:
    def __init__(self, tag, out, months, end, history):
        self.tag, self.out, self.months, self.end, self.history = (
            tag,
            out,
            months,
            end,
            history,
        )

    def __call__(self, db, tape, v, bp, start):
        result = account(db, tape, v, bp, start)
        fills, bids, _, counts, money, cash = result
        t, nav, peaks, risk = verify_positions(
            fills, v.entries, tape, db.series, bp, cash, bounds=(start, self.end)
        )
        executed = (
            {r["key"]: r["qty"] for r in bids},
            {x["key"]: (x["qty"], x["net"]) for x in fills},
        )
        require(len(executed[0]) == len(bids) and len(executed[1]) == len(fills))
        if self.tag["gate"] == "all":
            self.history[start] = executed
        dif = effects(self.history[start], executed)
        if self.tag["ledger"] == "capped":
            require(
                not any(
                    dif[k]
                    for k in (
                        "added",
                        "added_orders",
                        "larger",
                        "raised_orders",
                        "worse",
                    )
                )
            )
        stress = fsum(realized(v.entries[x["key"]], bp) * x["risk"] for x in fills)
        self.out["starts"].append(
            dict(
                **self.tag,
                start=iso(start),
                n=len(fills),
                orders=len(bids),
                net=fsum(x["net"] for x in fills),
                first_loss=sum(x["net"] < 0 and x["first"] > 0 for x in fills),
                slots=counts["peak_slots"],
                stress=stress,
                **money,
                **risk,
                **dif,
                nav_back=float(nav.max() - nav[-1]),
                giveback=fsum(max(0.0, x["peak"] - max(0.0, x["net"])) for x in peaks),
            )
        )
        if bp == 14 and self.tag["sample"] != "recent":
            i = self.months.index(start)
            self.out["periods"].extend(windows(t, nav, fills, self.tag, self.months, i))
            if i == 0:
                for a, b in itertools.pairwise(self.months):
                    self.out["monthly"].append(
                        dict(
                            **self.tag,
                            start=iso(a),
                            end=iso(b),
                            n=sum(a <= x["entry_time"] < b for x in fills),
                            net=float(nav[t <= b][-1] - nav[t <= a][-1]),
                        )
                    )
        return result


def subset(v, gate, frame):
    return [p for p in v if gate == "all" or int(frame[p.key][gate])]


def fold(src, prior, path, base, dest, scope, pool, origins, bp):
    dest.mkdir()
    db = read(prior)
    bank = json.loads(path.read_text())
    rows = {r["key"]: r for r in loadcsv(base / "signals52.csv")}
    months = [SHIFT] if pool == "recent" else origins
    end = RIGHT if scope == "early" else END
    starts = months[:-1] if scope == "early" else months
    plans = [
        p
        for k, p in db.plans.items()
        if p.end >= starts[0]
        and (int(rows[k]["rank"]) > 12) == (pool == "reserve")
        and (scope != "selected" or int(rows[k]["positive"]))
    ]
    output = {
        n: []
        for n in (
            "accounts",
            "starts",
            "trades",
            "periods",
            "monthly",
            "weeks",
            "paired",
        )
    }
    with StudyTape(src) as tape:
        for arm in ARMS:
            ref, history = {}, {}
            require(bank[arm].keys() == db.events["runner"].keys())
            tests = [("all", "solo")]
            if arm != "sync":
                tests.extend(itertools.product(FILTERS, ("solo", "capped")))
            for gate, mode in tests:
                tag = {
                    "variant": arm,
                    "gate": gate,
                    "ledger": mode,
                    "fee": bp,
                    "sample": pool,
                }
                v = SimpleNamespace(
                    seq=subset(plans, gate, rows),
                    pending=db.pending,
                    rank=None,
                    entries={
                        p.key: bank[arm][p.key] for p in plans if p.key in bank[arm]
                    },
                )
                trace = Trace(tag, output, months, end, history)
                total, w, tx, *_ = group(
                    tape,
                    db,
                    v,
                    bp,
                    (starts[0], end),
                    starts,
                    "runner_cap" if mode == "capped" else "base",
                    ref if gate == "all" or mode == "capped" else {},
                    run_account=trace,
                )
                same(w.sum(), total["net"])
                if gate == "all":
                    original = tx
                    weekly = w
                admitted = {p.key for p in v.seq}
                this = {x["key"]: x for x in tx}
                fixed = blocked = removed_win = removed_loss = 0.0
                for x in original:
                    k = x["key"]
                    retain = k in admitted
                    z = x["net"] if retain else 0.0
                    fixed += z
                    if not retain:
                        blocked += x["net"]
                        removed_win += max(0.0, x["net"])
                        removed_loss += min(0.0, x["net"])
                    if k in this:
                        same(this[k]["net"] / this[k]["qty"], x["net"] / x["qty"])
                        require(retain)
                    if bp == 14 and gate != "all":
                        output["paired"].append(
                            dict(
                                **tag,
                                key=k,
                                prior=x["net"],
                                kept=int(retain),
                                fixed=z,
                                net=this.get(k, {}).get("net", 0.0),
                                peak=x["peak"],
                                side=x["side"],
                                market=x["market"],
                            )
                        )
                same(fixed + blocked, weekly.sum())
                output["accounts"].append(
                    dict(
                        **tag,
                        plans=len(v.seq),
                        **total,
                        fixed=fixed,
                        blocked=blocked,
                        skipped_win=removed_win,
                        skipped_loss=removed_loss,
                        allocation=total["net"] - fixed,
                        reduction=sum(
                            bool(v.entries[x["key"]].get("slice_time")) for x in tx
                        ),
                        never=sum(x["peak"] <= 1e-8 for x in tx),
                        paired_lower=interval(w - weekly)["lower"],
                    )
                )
                output["weeks"].extend(
                    dict(**tag, index=i, net=val) for i, val in enumerate(w)
                )
                for x in tx:
                    e = v.entries[x["key"]]
                    same(x["net"], realized(e, bp, False) * x["risk"])
                    ledger(dict(x, trial="runner_cap", fee=bp), tape, db)
                    output["trades"].append(
                        dict(
                            **tag,
                            **x,
                            partial=e.get("slice_time", 0),
                            stress=realized(e, bp) * x["risk"],
                        )
                    )
    for n, z in output.items():
        if z:
            export(dest / (n + ".csv"), z)
    print(dest, flush=True)


def run(pa48, pa51, early, dest, expected=None):
    protocol()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as scratch,
        ProcessPoolExecutor(max_workers=5) as workers,
    ):
        tasks = []

        def submit(src, prior, path, folder, scope, pools, origins):
            (folder / scope).mkdir()
            for fee in COSTS:
                for pool in reversed(pools):
                    tasks.append(
                        workers.submit(
                            fold,
                            src,
                            prior,
                            path,
                            folder,
                            folder / scope / (pool + "_" + str(fee)),
                            scope,
                            pool,
                            origins,
                            fee,
                        )
                    )

        if pa48.name != "skip":
            for panel, src, prior, folder, origins in inputs(pa48, dest, Path(scratch)):
                build(src, prior, folder)
                path = pa51 / panel / "paths51.json"
                submit(src, prior, path, folder, "selected", POOLS, origins)
                if panel == "combined":
                    submit(src, prior, path, folder, "raw", POOLS, origins)
        if early.name != "skip":
            folder = dest / "early"
            build(early, None, folder, True)
            submit(
                early,
                folder / "prior",
                folder / "paths51.json",
                folder,
                "early",
                ("primary", "reserve"),
                BOUND,
            )
        for task in tasks:
            task.result()
    if expected:
        require(inventory(dest) == inventory(expected))
        print("Equivalence confirmed")


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        raise SystemExit("probe_study.py PA48 PATHS51 EARLY DEST [EXPECTED]")
    run(*map(Path, sys.argv[1:]))
