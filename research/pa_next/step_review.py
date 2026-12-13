"""Hold the input universe fixed per comparison. Reconcile to PA52 before reading deltas."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from context_checks import realized
from opening_paths import read
from pair_review import idx, pick
from probe_review import test_gates
from probe_study import COSTS
from step_check import audit_path, collateral
from step_guard import STEPS
from step_paths import choices, frozen, panels
from step_study import origin, variants
from verify_minute import require, same


def reference(pa52, scope, sample, trial):
    old = pa52 / ("selected" if scope == "both" else scope.removesuffix("_both"))
    gate = "both" if scope.endswith("both") else "all"
    for fee in COSTS:
        prior = old / (sample + "_" + str(fee))
        for name, key, checks in [
            (
                "starts",
                "start",
                "net n orders slots max_single max_total stress dd_cash back nav_back positive_to_loss giveback",
            ),
            (
                "trades",
                "key",
                "net qty entry_time entry first trim final_px exit_end peak stress",
            ),
            (
                "accounts",
                "fee",
                "plans n orders net first dd_cash worst positive_starts positive_to_loss giveback",
            ),
        ]:
            target = idx(
                pick(
                    loadcsv(prior / (name + ".csv")),
                    variant="union",
                    ledger="solo",
                    gate=gate,
                ),
                key,
            )
            here = idx(pick(trial[name], fee=fee, variant="runner"), key)
            require(here.keys() == target.keys())
            for k, r in target.items():
                for field in checks.split():
                    same(here[k][field], r[field])


def checks(
    books,
    paths,
    sample,
    starts,
    flags,
    scope,
    *,
    controls="runner",
    experiments=variants,
    admission=None,
):
    r = books["accounts"]
    require(len(r) == len(COSTS) * len(list(experiments())))
    ctr = pick(r, variant=controls)
    original = pick(books["starts"], variant=controls)
    expected = {
        k
        for k, f in flags.items()
        if ((int(f["rank"]) <= 12) == (sample != "reserve"))
        and int(f["stamp"]) >= starts[0]
    }
    if scope in ("selected", "both"):
        expected = {k for k in expected if int(flags[k]["positive"])}
    if scope.endswith("both"):
        expected = {k for k in expected if int(flags[k]["both"])}
    for arm, mode in experiments():
        if admission is not None:
            expected = admission[arm]
        tag = {"variant": arm, "ledger": mode}
        table = {key: pick(rows, **tag) for key, rows in books.items()}
        require(len(table["starts"]) == len(starts) * 3)
        if sample != "recent":
            require(
                len(table["periods"])
                == sum(len(starts) + int(scope.startswith("early")) - n for n in (1, 3))
            )
        for fee in COSTS:
            filtered = {k: pick(v, fee=fee) for k, v in table.items()}
            (row,) = filtered["accounts"]
            start = filtered["starts"][0]
            tx = idx(filtered["trades"], "key")
            base = idx(pick(books["trades"], variant=controls, fee=fee), "key")
            same(len(expected), row["plans"])
            require(tx.keys() <= expected and len(filtered["starts"]) == len(starts))
            for field in [
                "n",
                "orders",
                "net",
                "slots",
                "max_single",
                "max_total",
                "worst",
            ]:
                if field in start:
                    same(start[field], row[field])
            same(row["n"], len(tx))
            same(row["net"], fsum(float(x["net"]) for x in tx.values()))
            same(row["net"], fsum(float(x["net"]) for x in filtered["weeks"]))
            same(
                row["positive_starts"],
                sum(float(x["net"]) > 0 for x in filtered["starts"]),
            )
            same(start["stress"], fsum(float(x["stress"]) for x in tx.values()))
            same(row["first"], sum(int(x["first"]) > 0 for x in tx.values()))
            same(
                row["second"],
                sum(x["reason"] in ("target", "gap_target") for x in tx.values()),
            )
            same(
                row["positive_to_loss"],
                sum(
                    float(x["peak"]) > 1e-8 and float(x["net"]) < 0 for x in tx.values()
                ),
            )
            for first, field in [(True, "give_first"), (False, "give_other")]:
                same(
                    row[field],
                    fsum(
                        max(0, float(x["peak"]) - max(0, float(x["net"])))
                        for x in tx.values()
                        if bool(int(x["first"])) == first
                    ),
                )
            same(row["giveback"], float(row["give_first"]) + float(row["give_other"]))
            for k, x in tx.items():
                leg = paths[arm][k]
                for name in (
                    "first",
                    "trim",
                    "entry_time",
                    "exit_end",
                    "stop",
                    "final_px",
                ):
                    same(leg[name], x[name])
                same(x["net"], realized(leg, fee, False) * float(x["risk"]))
                same(x["stress"], realized(leg, fee) * float(x["risk"]))
            if arm == controls:
                continue
            if mode == "bounded":
                require(
                    tx.keys() <= base.keys()
                    and all(
                        float(x["qty"]) <= float(base[k]["qty"]) for k, x in tx.items()
                    )
                )
                require(
                    not any(
                        int(x[f])
                        for x in filtered["starts"]
                        for f in ("added", "added_orders", "larger", "raised_orders")
                    )
                )
            allocation = idx(filtered["effects"], "key")
            require(allocation.keys() == base.keys() | tx.keys())
            for k, item in allocation.items():
                eq = (
                    realized(paths[arm][k], fee, False) * float(base[k]["risk"])
                    if k in base
                    else 0
                )
                same(item["fixed"], eq)
                same(item["original"], base[k]["net"] if k in base else 0)
                same(item["net"], tx[k]["net"] if k in tx else 0)
                same(
                    item["net"],
                    fsum(
                        float(item[z])
                        for z in ("original", "path", "missed", "resized", "new")
                    ),
                )
            for field in (
                "original",
                "fixed",
                "net",
                "path",
                "missed",
                "resized",
                "new",
            ):
                same(row[field], fsum(float(z[field]) for z in allocation.values()))
        if arm != controls:
            result = test_gates(
                table["accounts"],
                ctr,
                table["starts"],
                original,
                table.get("periods", []),
                scope.startswith("early"),
            )
            ext = []
            for name, ok in [
                (
                    "scale",
                    all(
                        int(x["first"]) > 0 and int(x["second"]) > 0
                        for x in table["accounts"]
                    ),
                ),
                (
                    "same_size_loss",
                    all(int(x["deeper_fixed"]) == 0 for x in table["accounts"]),
                ),
                (
                    "less_best",
                    all(float(x["excluding_best"]) > 0 for x in table["accounts"]),
                ),
            ]:
                if not ok:
                    ext.append(name)
            yield dict(
                **tag,
                legacy=result["passed"],
                passed=int(result["passed"] and not ext),
                failed=" ".join([result["failed"], *ext]).strip(),
            )


def panel(name, src, prior, out, origins, pa52, paths, run):
    out.mkdir()
    db = read(prior)
    bank = json.loads((paths / "paths53.json").read_text())
    flags = idx(loadcsv(pa52 / "signals52.csv"), "key")
    stock = defaultdict(list)
    ref = db.events["runner"]
    require(set(bank) == set(STEPS) and db.plans.keys() == flags.keys())
    with StudyTape(src) as tape:
        for arm, items in bank.items():
            require(items.keys() == ref.keys())
            count = sum(
                audit_path(db.plans[k], e, ref[k], tape, arm) for k, e in items.items()
            )
            stock["paths"].append(
                {
                    "variant": arm,
                    "n": len(items),
                    "updates": count,
                    "immediate": sum(
                        e["trim"] not in (0, ref[k]["trim"]) for k, e in items.items()
                    ),
                    "earlier": sum(
                        e["exit_end"] < ref[k]["exit_end"] for k, e in items.items()
                    ),
                }
            )
    bank["runner"] = ref
    for scope, pools in choices(name):
        for sample in pools:
            folder = run / scope / sample
            tables = {p.stem: loadcsv(p) for p in sorted(folder.glob("*.csv"))}
            reference(pa52, scope, sample, tables)
            starts, _ = origin(scope, sample, origins)
            tag = {"scope": scope, "sample": sample}
            stock["gates"].extend(
                dict(**tag, **x)
                for x in checks(tables, bank, sample, starts, flags, scope)
            )
            tx = pick(tables["trades"], variant="runner", fee=14)
            for m in (1, 5, 10, 20, 30, 50, 100):
                stock["margin"].append(dict(**tag, **collateral(tx, m)))
            if scope.endswith("both"):
                # Compare the complete admission + exit intervention to the unfiltered runner.
                group = (
                    run
                    / ("selected" if scope == "both" else scope.removesuffix("_both"))
                    / sample
                )
                base = idx(
                    pick(loadcsv(group / "trades.csv"), variant="runner", fee=14), "key"
                )
                for arm, mode in variants():
                    current = idx(
                        pick(tables["trades"], variant=arm, ledger=mode, fee=14), "key"
                    )
                    common = current.keys() & base.keys()
                    fixed = fsum(
                        realized(bank[arm][k], 14, False) * float(base[k]["risk"])
                        for k in sorted(common)
                    )
                    resized = (
                        fsum(float(current[k]["net"]) for k in sorted(common)) - fixed
                    )
                    fresh = fsum(
                        float(current[k]["net"])
                        for k in sorted(current.keys() - base.keys())
                    )
                    same(
                        fixed + resized + fresh,
                        fsum(float(x["net"]) for x in current.values()),
                    )
                    stock["cross"].append(
                        dict(
                            **tag,
                            variant=arm,
                            ledger=mode,
                            common=len(common),
                            fixed=fixed,
                            resized=resized,
                            fresh=fresh,
                            net=fixed + resized + fresh,
                            added=len(current) - len(common),
                            raised=sum(
                                float(current[k]["qty"]) > float(base[k]["qty"])
                                for k in common
                            ),
                            worse=sum(
                                float(x["net"])
                                < min(0, float(base[k]["net"]) if k in base else 0)
                                - 1e-8
                                for k, x in current.items()
                            ),
                        )
                    )
    for key, values in stock.items():
        export(out / (key + ".csv"), values)
    print(
        name, len(stock["gates"]), sum(x["passed"] for x in stock["gates"]), flush=True
    )


def review(root, paths, run, dest, expected=None):
    frozen()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as tmp,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        jobs = [
            pool.submit(panel, n, s, p, o, a, b, paths / n, run / n)
            for n, s, p, o, a, b in panels(root, dest, Path(tmp))
        ]
        for j in jobs:
            j.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    review(*map(Path, sys.argv[1:]))
