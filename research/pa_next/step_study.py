"""Separate changes in exit paths, size, new trades and skipped entries."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from context_checks import realized
from opening_paths import read
from pair_review import idx
from probe_archive import RIGHT
from probe_study import COSTS, Trace
from protect_review import ledger
from protect_study import group
from recent_inputs import END, SHIFT
from recent_replay import interval
from step_guard import STEPS
from step_paths import choices, frozen, panels
from verify_minute import require, same


def variants():
    yield "runner", "solo"
    for name in STEPS:
        for method in ("solo", "bounded"):
            yield name, method


def origin(scope, pool, origins):
    return (
        [SHIFT]
        if pool == "recent"
        else origins[:-1]
        if scope.startswith("early")
        else origins
    ), RIGHT if scope.startswith("early") else END


def eligible(flags, scope, pool, start):
    return {
        k
        for k, r in flags.items()
        if int(r["stamp"]) >= start
        and (int(r["rank"]) > 12) == (pool == "reserve")
        and (scope.startswith(("raw", "early")) or int(r["positive"]))
        and (not scope.endswith("both") or int(r["both"]))
    }


def stage(e):
    return "first" if e["first"] else "trim" if e["trim"] else "whole"


def compare(before, tx, paths, fee):
    now = {x["key"]: x for x in tx}
    seen = set()
    for x in before:
        k = x["key"]
        seen.add(k)
        e = paths[k]
        net = realized(e, fee, False) * x["risk"]
        y = now.get(k)
        final = y["net"] if y else 0.0
        if y:
            same(final / y["risk"], net / x["risk"])
        yield {
            "key": k,
            "market": x["market"],
            "prior": stage(x),
            "stage": stage(e),
            "original": x["net"],
            "fixed": net,
            "net": final,
            "path": net - x["net"],
            "missed": -net if not y else 0.0,
            "resized": final - net if y else 0.0,
            "new": 0.0,
            "lost": int(not y),
            "added": 0,
            "earlier": int(e["exit_end"] < x["exit_end"]),
            "prior_peak": x["peak"],
            "peak": y["peak"] if y else 0.0,
        }
    for y in tx:
        if y["key"] not in seen:
            yield {
                "key": y["key"],
                "market": y["market"],
                "prior": "new",
                "stage": stage(y),
                "original": 0.0,
                "fixed": 0.0,
                "net": y["net"],
                "path": 0.0,
                "missed": 0.0,
                "resized": 0.0,
                "new": y["net"],
                "lost": 0,
                "added": 1,
                "earlier": 0,
                "prior_peak": 0.0,
                "peak": y["peak"],
            }


def fold(src, prior, folder, plans, scope, pool, origins, dest):
    db = read(prior)
    bank = json.loads((plans / "paths53.json").read_text())
    bank["runner"] = db.events["runner"]
    simulate_accounts(src, db, folder, bank, scope, pool, origins, dest)


def simulate_accounts(
    src,
    db,
    folder,
    bank,
    scope,
    pool,
    origins,
    dest,
    *,
    controls="runner",
    experiments=variants,
    admission=None,
):
    starts, end = origin(scope, pool, origins)
    flags = idx(loadcsv(folder / "signals52.csv"), "key")
    chosen = eligible(flags, scope, pool, starts[0])
    sequences = {}
    for arm, _ in experiments():
        keys = chosen if admission is None else admission[arm]
        seq = [p for k, p in db.plans.items() if k in keys]
        require(len(seq) == len(keys))
        sequences[arm] = seq
    tables = {
        name: []
        for name in (
            "accounts",
            "starts",
            "trades",
            "effects",
            "monthly",
            "periods",
            "weeks",
        )
    }
    with StudyTape(src) as tape:
        for bp in COSTS:
            ref, hist = {}, {}
            for arm, mode in experiments():
                seq = sequences[arm]
                control = arm == controls
                tag = {
                    "variant": arm,
                    "ledger": mode,
                    "sample": pool,
                    "fee": bp,
                    "gate": "all" if control else "staged",
                }
                view = SimpleNamespace(
                    seq=seq, entries=bank[arm], pending=db.pending, rank=None
                )
                trace = Trace(tag, tables, origins, end, hist)
                bounded = mode == "bounded"
                total, w, tx, *_ = group(
                    tape,
                    db,
                    view,
                    bp,
                    (starts[0], end),
                    starts,
                    "runner_cap" if bounded else "base",
                    ref if control or bounded else {},
                    run_account=trace,
                )
                if control:
                    base, base_w = tx, w
                dif = list(compare(base, tx, bank[arm], bp))
                values = {
                    k: fsum(z[k] for z in dif)
                    for k in (
                        "original",
                        "fixed",
                        "net",
                        "path",
                        "missed",
                        "resized",
                        "new",
                    )
                }
                same(values.pop("net"), total["net"])
                same(values["original"] + values["path"], values["fixed"])
                same(
                    values["fixed"]
                    + values["resized"]
                    + values["missed"]
                    + values["new"],
                    total["net"],
                )
                same(w.sum(), total["net"])
                tables["accounts"].append(
                    dict(
                        **tag,
                        plans=len(seq),
                        **total,
                        **values,
                        paired_lower=interval(w - base_w)["lower"],
                        deeper_fixed=sum(
                            z["fixed"] < min(0, z["original"]) - 1e-8 for z in dif
                        ),
                        give_first=fsum(
                            max(0, x["peak"] - max(0, x["net"]))
                            for x in tx
                            if x["first"]
                        ),
                        give_other=fsum(
                            max(0, x["peak"] - max(0, x["net"]))
                            for x in tx
                            if not x["first"]
                        ),
                    )
                )
                tables["weeks"].extend(
                    dict(**tag, index=i, net=z) for i, z in enumerate(w)
                )
                if not control:
                    tables["effects"].extend(dict(**tag, **z) for z in dif)
                for x in tx:
                    k = x["key"]
                    e = bank[arm][k]
                    same(x["net"], realized(e, bp, False) * x["risk"])
                    ledger(dict(x, trial="runner_cap", fee=bp), tape, db)
                    steps = [j for j in e.get("steps", []) if j[4] != j[5]]
                    tables["trades"].append(
                        dict(
                            **tag,
                            **x,
                            stress=realized(e, bp) * x["risk"],
                            step_count=len(steps),
                            step_at=steps[0][0] if steps else 0,
                        )
                    )
    dest.mkdir()
    for table, rows in tables.items():
        if rows:
            export(dest / (table + ".csv"), rows)
    print(dest, flush=True)


def run(root, plans, dest, expected=None):
    frozen()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as tmp,
        ProcessPoolExecutor(max_workers=5) as workers,
    ):
        tasks = []
        for name, src, prior, out, origins, folder in panels(root, dest, Path(tmp)):
            out.mkdir()
            for scope, pools in choices(name):
                (out / scope).mkdir()
                for pool in pools:
                    tasks.append(
                        workers.submit(
                            fold,
                            src,
                            prior,
                            folder,
                            plans / name,
                            scope,
                            pool,
                            origins,
                            out / scope / pool,
                        )
                    )
        for t in tasks:
            t.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
