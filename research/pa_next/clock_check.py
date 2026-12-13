"""Independent selections, realized-loss checks, PA56 parity and winner removal."""

import json
import sys
from collections import defaultdict
from math import fsum
from pathlib import Path
from types import SimpleNamespace

from analog_study import account
from attempt_run import inventory
from balance_study import StudyTape
from clock_study import ARMS, POOLS, choose, features, joint, manifest, scenarios
from compare import export, loadcsv
from cushion_check import series, validate
from pair_review import idx, pick
from probe_study import COSTS
from room_transfer import ORIGINS
from route_review import attribution, independent
from step_paths import simulate
from step_review import checks
from step_sensitivity import simulate as replay
from step_study import origin
from verify_minute import require, same


def parity(folder, tables):
    for f, key in (
        ("accounts", "fee"),
        ("monthly", "start"),
        ("starts", "start"),
        ("trades", "key"),
    ):
        if f not in tables:
            require(f == "monthly" and not (folder / (f + ".csv")).exists())
            continue
        records = loadcsv(folder / (f + ".csv"))
        for fee in COSTS:
            a = idx(pick(records, fee=fee), key)
            b = idx(pick(tables[f], fee=fee, variant="ny"), key)
            require(a.keys() == b.keys())
            for k, r in a.items():
                for field, v in r.items():
                    if (
                        field
                        not in (
                            "variant",
                            "added",
                            "worse",
                            "larger",
                            "reduced",
                            "added_orders",
                            "raised_orders",
                            "paired_lower",
                            "original",
                            "new",
                            "missed",
                            "fixed",
                            "resized",
                            "path",
                            "gate",
                            "deeper_fixed",
                        )
                        and b[k][field] != v
                    ):
                        same(b[k][field], v)


def admitted(flags, pool, start, old):
    NY = independent({k: f for k, f in flags.items() if k in old}, "both", pool, start)[
        "turn_only"
    ]
    added = {k: f for k, f in flags.items() if k not in old}
    A = independent(added, "both", pool, start)["turn_only"]
    B = independent(
        {k: dict(r, positive=r["adapt"]) for k, r in added.items()}, "both", pool, start
    )["turn_only"]
    early = {k for k in A if int(flags[k]["stamp"]) % 86400 < 25200}
    result = {
        "ny": NY,
        "shared": NY | A,
        "zero": NY | early,
        "seven": NY | (A - early),
        "adapted": NY | B,
        "extra": A,
        "local": B,
    }
    require(result == choose(list(flags.values()), pool))
    return result


def omission(db, tape, seq, entries, start, fee, row, tag, out):
    tx, _bids, ref = replay(db, tape, seq, entries, fee, start)
    for key in ("orders", "n", "net", "dd_cash", "giveback"):
        same(ref[key], row[key])
    ranked = sorted(tx, key=tx.get, reverse=True)
    for n in (1, 2):
        skip = ranked[:n]
        if len(skip) < n or tx[skip[-1]] <= 0:
            continue
        new, _, money = replay(
            db, tape, [p for p in seq if p.key not in skip], entries, fee, start
        )
        require(set(skip).isdisjoint(new))
        fixed = fsum(x for k, x in tx.items() if k not in skip)
        if n == 1:
            same(fixed, row["excluding_best"])
        out["omitted"].append(
            dict(
                **tag,
                omit=n,
                removed=" ".join(skip),
                original=ref["net"],
                fixed=fixed,
                added=len(set(new) - set(tx)),
                **money,
            )
        )


def trace(db, tape, seq, entries, start, fee, tag, out):
    seen = {}

    def capture(t, block, held, cash, limits):
        for p in block:
            seen[p.key] = {
                "stamp": t,
                "cash": cash,
                "held": len(held),
                "limit": limits[p.key],
            }

    f, b, _, _, _, _ledger = account(
        db,
        tape,
        SimpleNamespace(seq=seq, entries=entries, pending=db.pending, rank=None),
        fee,
        start,
        observe=capture,
    )
    done = idx(f, "key")
    placed = idx(b, "key")
    for p in seq:
        r = seen[p.key]
        k = p.key
        out["decisions"].append(
            dict(
                **tag,
                key=k,
                **r,
                bid=int(k in placed),
                qty=placed[k]["qty"] if k in placed else 0,
                net=done[k]["net"] if k in done else "",
                hit=int(k in done),
            )
        )


def run(root, folder, trial, dest, expected=None):
    manifest()
    dest.mkdir()
    db = joint(root, folder)
    flags = idx(features(root, folder), "key")
    old = idx(loadcsv(root / "ny" / "structure.csv"), "key")
    entries = json.loads((trial / "exits.json").read_text())
    out = defaultdict(list)
    required = set()
    with StudyTape(root) as tape:
        for k, e in entries.items():
            p = db.plans[k]
            b = simulate(p, db.table[k], tape, "fade_mid")
            bars, rows = series(p, db.table[k], b, tape)
            out["paths"].append(validate(p, b, e, tape, "cushion_cost", bars, rows))
        for pool in POOLS:
            starts, _ = origin("both", pool, ORIGINS)
            selected = admitted(flags, pool, starts[0], old)
            required.update(set.union(*selected.values()))
            tables = {f.stem: loadcsv(f) for f in (trial / pool).glob("*.csv")}
            parity(root / "ny" / pool, tables)
            for r in checks(
                tables,
                {a: entries for a in ARMS},
                pool,
                starts,
                flags,
                "both",
                controls="ny",
                experiments=scenarios,
                admission=selected,
            ):
                extras = []
                rows = pick(tables["starts"], variant=r["variant"])
                if any(int(x["worse"]) for x in rows):
                    extras.append("added_or_deeper_loss")
                constraints = [
                    x for x in r["failed"].split() if x != "no_growth"
                ] + extras
                out["gates"].append(
                    dict(
                        sample=pool,
                        **r,
                        without_order_count=int(not constraints),
                        economic_fail=" ".join(constraints),
                    )
                )
            for row in tables["accounts"]:
                arm = row["variant"]
                fee = int(row["fee"])
                tag = {"variant": arm, "sample": pool, "fee": fee}
                tx = pick(tables["trades"], **tag)
                base = idx(pick(tables["trades"], fee=fee, variant="ny"), "key")
                for x in tx:
                    k = x["key"]
                    detail = attribution(x, entries[k], base, flags[k], fee)
                    same(detail["net"] - float(x["slip"]), x["stress"])
                    out["orders"].append(
                        dict(
                            **tag,
                            clock=flags[k]["window"],
                            qty=x["qty"],
                            stop=x["stop"],
                            reason=x["reason"],
                            fill=x["final_px"],
                            peak=x["peak"],
                            trim=x["trim"],
                            **detail,
                        )
                    )
                same(row["extra_stop"], fsum(float(x["stress"]) for x in tx))
                if arm in ("ny", "shared", "adapted"):
                    seq = [p for k, p in db.plans.items() if k in selected[arm]]
                    omission(db, tape, seq, entries, starts[0], fee, row, tag, out)
                    trace(db, tape, seq, entries, starts[0], fee, tag, out)
    require(required & db.events["runner"].keys() == entries.keys())
    for name, rows in sorted(out.items()):
        export(dest / (name + ".csv"), rows)
        print(name, len(rows), flush=True)
    print(
        "passed",
        sum(x["passed"] for x in out["gates"]),
        sum(x["without_order_count"] for x in out["gates"]),
    )
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
