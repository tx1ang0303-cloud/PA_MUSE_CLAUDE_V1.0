"""Independent verification, displacements, concentration and strict economic gates."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from context_checks import realized
from opening_paths import read
from opening_study import POOLS
from pair_review import idx, pick
from probe_archive import BOUND
from probe_check import audit_signal, benchmark, check_early
from probe_signal import FILTERS, protocol
from probe_study import ARMS, COSTS
from recent_inputs import SHIFT
from slice_study import inputs
from verify_minute import require, same


def test_gates(data, control, origins, base_starts, periods, early):
    (row,) = pick(data, fee=14)
    (ref,) = pick(control, fee=14)
    base = {(x["fee"], x["start"]): x for x in base_starts}
    require(len(origins) == len(base) > 0 and len(data) == 3)
    tests = {
        "positive": all(float(x["net"]) > 0 for x in origins),
        "cost": all(float(x["net"]) > 0 for x in data),
        "shock": all(float(x["stress"]) > 0 for x in origins),
        "no_first_loss": all(not int(x["first_loss"]) for x in origins),
        "limits": all(
            int(x["slots"]) <= 5
            and float(x["max_single"]) <= 0.00250001
            and float(x["max_total"]) <= 0.01250001
            and not int(x["breaches"])
            for x in origins
        ),
        "no_growth": all(
            not int(x[f])
            for x in origins
            for f in ("added", "added_orders", "larger", "raised_orders", "worse")
        ),
        "draw": all(
            float(x["dd_cash"]) <= float(base[x["fee"], x["start"]]["dd_cash"]) + 1e-8
            for x in origins
        ),
        "no_giveback": all(
            float(x["giveback"]) <= 1e-8
            and float(x["nav_back"]) <= 1e-8
            and float(x["back"]) <= 1e-8
            and not int(x["positive_to_loss"])
            for x in origins
        ),
        "interval": float(row["lower"]) > 0 and float(row["paired_lower"]) > 0,
        "markets": not early
        and min(float(row[k + "_less_best"]) for k in ("crypto", "stock")) > 0,
        "periods": all(float(x["net"]) > 0 for x in periods),
        "beats_control": float(row["net"]) > float(ref["net"]),
        "debit": all(float(row[k]) >= float(ref[k]) - 1e-8 for k in ("debit", "worst")),
        "streak": int(row["streak"]) <= int(ref["streak"]),
        "relative_dd": float(row["dd"]) <= float(ref["dd"]) + 1e-10,
    }
    return {
        "passed": int(all(tests.values())),
        "failed": " ".join(k for k, v in tests.items() if not v),
    }


def reference(prior, fee, variant, tx, starts):
    selector = {"variant": variant, "fee": fee, "mode": "solo"}
    trades = idx(pick(loadcsv(prior / "trades.csv"), **selector), "key")
    saved = idx(pick(loadcsv(prior / "starts.csv"), **selector), "start")
    require(trades.keys() == tx.keys() and len(saved) == len(starts))
    for k, r in tx.items():
        for f in (
            "net",
            "qty",
            "entry_time",
            "exit_end",
            "peak",
            "first",
            "trim",
            "partial",
            "initial_stop",
        ):
            same(r[f], trades[k][f])
    for r in starts:
        for f in (
            "n",
            "net",
            "stress",
            "dd",
            "slots",
            "max_single",
            "max_total",
            "giveback",
            "back",
        ):
            same(r[f], saved[r["start"]][f])


def displacement(before, after, gate, flags):
    retained = before.keys() & after.keys()
    new = after.keys() - before.keys()
    missing = before.keys() - after.keys()

    def net(d, k):
        return float(d[k]["net"])

    kept = {k for k in before if int(flags[k][gate])}
    require(retained <= kept)
    for k in retained:
        same(
            net(before, k) / float(before[k]["qty"]),
            net(after, k) / float(after[k]["qty"]),
        )
    unseen = {k for k in before if float(before[k]["peak"]) <= 1e-8}
    never = {k for k in after if float(after[k]["peak"]) <= 1e-8}
    return {
        "fixed": fsum(net(before, k) for k in sorted(kept)),
        "kept": len(kept),
        "dropped": len(before) - len(kept),
        "prior_never": len(unseen),
        "avoided_never": len(unseen - kept),
        "new_never": len(never & new),
        "lost": len(missing & kept),
        "missed": fsum(-net(before, k) for k in sorted(missing & kept)),
        "resized": fsum(net(after, k) - net(before, k) for k in sorted(retained)),
        "new": len(new),
        "fresh": fsum(net(after, k) for k in sorted(new)),
        "raised": sum(
            float(after[k]["qty"]) > float(before[k]["qty"]) for k in retained
        ),
        "worse": sum(
            net(after, k) < min(0.0, net(before, k) if k in before else 0.0) - 1e-8
            for k in after
        ),
    }


def aligned_debit(e, tape, lags):
    # Sensitivity only: entry may owe full debit; partial/final exit may forgo credit.
    s = e["symbol"]
    raw, rates = tape.prices("range", s)
    penalty = 0.0
    for stamp, rate in rates[
        (rates[:, 0] >= e["entry_time"]) & (rates[:, 0] < e["exit_end"])
    ]:
        if stamp not in lags[s]:
            continue
        op = raw[raw[:, 0].searchsorted(stamp), 1]
        cost = rate * op * e["side"]
        partial = e["first"] or e["trim"]
        if stamp == e["entry_time"]:
            penalty += max(0.0, cost)
        elif stamp == e["exit_end"] - 60:
            penalty += max(0.0, -cost) * (0.5 if partial and partial < stamp else 1)
        elif stamp == partial:
            penalty += max(0.0, -cost) * 0.5
    return penalty


def check_account(
    folder, tag, expected, prior, flags, bank, eligible, tape, lags, report
):
    tables = {
        k: loadcsv(folder / (k + ".csv"))
        for k in ("accounts", "starts", "trades", "weeks")
    }
    require(len(tables["accounts"]) == 15)
    for arm in ARMS:
        baseline = pick(tables["trades"], variant=arm, gate="all")
        before = idx(baseline, "key")
        path = [
            (k, realized(bank[arm][k], 14, False))
            for k in sorted(eligible)
            if k in bank[arm]
        ]
        if tag["fee"] == 14:
            for gate in FILTERS if arm != "sync" else ():
                for kind, pairs in (
                    ("fixed_USDT", [(k, float(x["net"])) for k, x in before.items()]),
                    ("paths_R", path),
                ):
                    report["shuffle"].append(
                        dict(
                            **tag,
                            variant=arm,
                            gate=gate,
                            kind=kind,
                            **benchmark(pairs, gate, flags),
                        )
                    )
        for row in pick(tables["accounts"], variant=arm):
            gate = row["gate"]
            selector = {"variant": arm, "ledger": row["ledger"], "gate": gate}
            data = {k: pick(v, **selector) for k, v in tables.items()}
            records = data["starts"]
            require(len(records) == expected)
            tx = idx(data["trades"], "key")
            select = (
                eligible
                if gate == "all"
                else {k for k in eligible if int(flags[k][gate])}
            )
            require(tx.keys() <= select and len(select) == int(row["plans"]))
            same(row["n"], len(tx))
            same(row["net"], fsum(float(x["net"]) for x in tx.values()))
            same(row["net"], fsum(float(x["net"]) for x in data["weeks"]))
            same(records[0]["stress"], fsum(float(x["stress"]) for x in tx.values()))
            for f in (
                "net",
                "n",
                "orders",
                "max_total",
                "positive_to_loss",
                "giveback",
                "dd_cash",
            ):
                same(records[0][f], row[f])
            same(row["first"], sum(int(x["first"]) > 0 for x in tx.values()))
            same(
                row["positive_to_loss"],
                sum(
                    float(x["net"]) < 0 and float(x["peak"]) > 1e-8 for x in tx.values()
                ),
            )
            same(
                row["giveback"],
                fsum(
                    max(0, float(x["peak"]) - max(0, float(x["net"])))
                    for x in tx.values()
                ),
            )
            bind = 0.0
            for k, x in tx.items():
                e = bank[arm][k]
                same(x["net"], realized(e, tag["fee"], False) * float(x["risk"]))
                same(x["stress"], realized(e, tag["fee"]) * float(x["risk"]))
                if lags:
                    bind += aligned_debit(e, tape, lags) * float(x["units"])
            if gate == "all":
                if prior:
                    reference(prior, tag["fee"], arm, tx, records)
                continue
            diff = displacement(before, tx, gate, flags)
            same(diff["fixed"], row["fixed"])
            same(diff["missed"] + diff["resized"] + diff["fresh"], row["allocation"])
            same(diff["worse"], records[0]["worse"])
            if row["ledger"] == "capped":
                require(not diff["new"] and not diff["worse"] and not diff["raised"])
            report["effects"].append(
                dict(
                    **tag,
                    **selector,
                    **diff,
                    lag_debit=bind,
                    adverse_net=float(row["net"]) - bind,
                )
            )
    return tables


def panel(name, src, prior, bankpath, pa51, folder, dest, origins):
    dest.mkdir()
    db = read(prior)
    early = name == "early"
    data = defaultdict(list)
    bank = json.loads(bankpath.read_text())
    flags = idx(loadcsv(folder / "signals52.csv"), "key")
    require(db.plans.keys() == flags.keys())
    training = {} if early else idx(loadcsv(prior / "evidence.csv"), "key")
    lags = {}
    with StudyTape(src) as tape:
        if early:
            data["funding"] = check_early(src, prior, tape, db, bank)
            with np.load(src / "offsets.npz") as z:
                lags = {s: {t for t, delay in z[s] if delay} for s in z.files}
        for k, p in db.plans.items():
            z = flags[k]
            raw, _ = tape.prices("range", p.symbol)
            j = raw[:, 0].searchsorted(p.end)
            audit_signal(raw[j - 15 : j], p, z, float(db.table[k]["edge"]))
            same(z["rank"], db.table[k]["rank"])
            same(z["positive"], 0 if early else training[k]["positive"])
            require(
                z["symbol"] == p.symbol
                and int(z["side"]) == p.side
                and int(z["stamp"]) == p.end
            )
        scopes = (
            ("early",)
            if early
            else ("selected", "raw")
            if name == "combined"
            else ("selected",)
        )
        for scope in scopes:
            for sample in POOLS[:2] if early else POOLS:
                eligible = {
                    k
                    for k, x in flags.items()
                    if (scope != "selected" or int(x["positive"]))
                    and (int(x["rank"]) > 12) == (sample == "reserve")
                    and int(x["stamp"]) >= (SHIFT if sample == "recent" else origins[0])
                }
                n = 1 if sample == "recent" else len(origins) - int(early)
                controls = pa51 / name / sample if scope == "selected" else None
                full, starts, windows = [], [], []
                for bp in COSTS:
                    d = folder / scope / f"{sample}_{bp}"
                    t = check_account(
                        d,
                        {"scope": scope, "sample": sample, "fee": bp},
                        n,
                        controls,
                        flags,
                        bank,
                        eligible,
                        tape,
                        lags,
                        data,
                    )
                    full += t["accounts"]
                    starts += t["starts"]
                    if bp == 14 and sample != "recent":
                        periods = loadcsv(d / "periods.csv")
                        actual = loadcsv(d / "monthly.csv")
                        count = n if early else n - 1
                        require(
                            len(periods) == (count * 2 - 2) * 15
                            and len(actual) == count * 15
                        )
                        windows = periods + actual
                for arm in ("union", "pair_floor"):
                    for gate in FILTERS:
                        for mode in ("solo", "capped"):
                            selector = {"variant": arm, "ledger": mode, "gate": gate}
                            control = {"variant": arm, "gate": "all"}
                            gates = test_gates(
                                pick(full, **selector),
                                pick(full, **control),
                                pick(starts, **selector),
                                pick(starts, **control),
                                pick(windows, **selector),
                                early,
                            )
                            data["gates"].append(
                                dict(scope=scope, sample=sample, **selector, **gates)
                            )
    for table, rows in data.items():
        if rows:
            export(dest / (table + ".csv"), rows)
    print(name, len(data["gates"]), sum(x["passed"] for x in data["gates"]), flush=True)


def run(pa48, pa51, history, tests, old, dest, expected=None):
    protocol()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as scratch,
        ProcessPoolExecutor(max_workers=4) as workers,
    ):
        tasks = []
        for name, src, prior, out, origins in inputs(pa48, dest, Path(scratch)):
            tasks.append(
                workers.submit(
                    panel,
                    name,
                    src,
                    prior,
                    pa51 / "firstPaths" / name / "paths51.json",
                    pa51 / "firstBooks",
                    tests / name,
                    out,
                    origins,
                )
            )
        tasks.append(
            workers.submit(
                panel,
                "early",
                history,
                old / "early" / "prior",
                old / "early" / "paths51.json",
                None,
                old / "early",
                dest / "early",
                BOUND,
            )
        )
        for task in tasks:
            task.result()
    if expected:
        require(inventory(dest) == inventory(expected))
        print("Audit identical")


if __name__ == "__main__":
    if len(sys.argv) not in (7, 8):
        raise SystemExit(
            "probe_review.py PA48 PA51 HISTORY REPLAY OLD AUDIT [EXPECTED]"
        )
    run(*map(Path, sys.argv[1:]))
