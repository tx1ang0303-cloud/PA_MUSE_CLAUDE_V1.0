"""Replay pre-sale locks under each original bid ceiling, without reallocating orders."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import source
from chain_study import iso
from compare import export, loadcsv
from equity_fit import manifest
from equity_guard import MODES
from equity_study import JOBS, details, replay, select
from older_fit import halves
from older_study import limits, segments
from opening_paths import read
from probe_study import windows
from runner_ledger import Valuation, agree, cycle
from runner_paths import load
from step_paths import simulate
from verify_minute import require, same

ANCHORS = ("prior", "bounded", "both")


def extension():
    manifest()
    data = (
        Path(__file__)
        .with_name("equity62_exits.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    require(
        sha256(data).hexdigest()
        == "62e174119225608d3b497ef1f296d6c2db1902ad68cb08dad0693f365c9860a8"
    )


def revision(db, book, mode, keys):
    result = {}
    for k in sorted(keys):
        if k not in book.bank["halves"]:
            continue
        old = book.bank["halves"][k]
        p = db.plans[k]
        e = simulate(p, db.table[k], book.tape, mode)
        require(
            e
            and e["trial"] == mode
            and not e["missing"]
            and e["exit_end"] <= old["exit_end"]
        )
        for f in ("entry", "entry_time", "side", "initial_stop", "unit"):
            same(old[f], e[f])
        require(p.side * (e["stop"] - p.stop) >= 0)
        for v in ("first", "trim"):
            if e[v]:
                require(e[v] == old[v])
        if not e["locks"]:
            for f in ("exit_end", "reason", "final_px", "first", "trim", "stop"):
                require(e[f] == old[f])
        result[k] = e
    return Valuation(book.tape, {"halves": result})


def restrict(db, book, seq, t, base):
    raw = cycle(
        db, book, seq, "halves", t, "first_gain", {c: r.bids for c, r in base.items()}
    )
    out = agree(db, book, seq, "halves", t, "first_gain", raw)
    for c, r in out.items():
        z = base[c]
        require(r.tx.keys() <= z.tx.keys() and r.bids.keys() <= z.bids.keys())
        for k, x in r.tx.items():
            y = z.tx[k]
            require(
                x["qty"] <= y["qty"]
                and x["entry_time"] == y["entry_time"]
                and x["exit_end"] <= y["exit_end"]
            )
    return out


def changes(base, r, fields, detail):
    losses = back = 0.0
    larger = worse = changed = removed = 0
    for k, y in sorted(base.tx.items()):
        x = r.tx.get(k, {})
        n = x.get("net", 0.0)
        b = x.get("giveback", 0.0)
        harm = min(0.0, y["net"]) - min(0.0, n)
        losses += max(0.0, harm)
        added = b - y["giveback"]
        back += max(0.0, added)
        larger += int(harm > 1e-8)
        worse += int(added > 1e-8)
        removed += int(not x)
        shifted = bool(
            x and (x["exit_end"] != y["exit_end"] or x["final_px"] != y["final_px"])
        )
        changed += int(shifted)
        if detail is not None:
            detail.append(
                dict(
                    **fields,
                    key=k,
                    symbol=y["symbol"],
                    entry=y["entry_time"],
                    old_end=y["exit_end"],
                    end=x.get("exit_end", 0),
                    old=y["net"],
                    net=n,
                    old_back=y["giveback"],
                    back=b,
                    old_qty=y["qty"],
                    qty=x.get("qty", 0),
                    old_why=y["reason"],
                    why=x.get("reason", "skipped"),
                    shifted=int(shifted),
                    larger=int(harm > 1e-8),
                    more_back=int(added > 1e-8),
                )
            )
    return {
        "larger": larger,
        "lost": losses,
        "worse": worse,
        "more_back": back,
        "changed": changed,
        "removed": removed,
    }


def work(root, fit, group, panel):
    if group == "history":
        db, src = read(root / "earlypath"), root / "early"
    else:
        db, src = source(root / "later", panel)
    data = loadcsv(fit / "calls.csv")
    out = defaultdict(list)
    with StudyTape(src) as tape:
        book = Valuation(
            tape,
            {"halves": halves(db, tape)} if group == "history" else load(root / "bank"),
        )
        chosen = {
            p.key
            for pool in ("primary", "reserve")
            for p in select(data, db, group, panel, pool)[0]
        }
        updated = {mode: revision(db, book, mode, chosen) for mode in MODES}
        for mode, opened in updated.items():
            for k, e in opened.bank["halves"].items():
                for t, mark, funding, reserve, before, after, armed in e["locks"]:
                    out["locks"].append(
                        {
                            "group": group,
                            "panel": panel,
                            "mode": mode,
                            "key": k,
                            "symbol": e["symbol"],
                            "side": e["side"],
                            "entry": e["entry"],
                            "begin": e["entry_time"],
                            "end": e["exit_end"],
                            "first": e["first"],
                            "trim": e["trim"],
                            "time": t,
                            "mark": mark,
                            "funding": funding,
                            "reserve": reserve,
                            "before": before,
                            "after": after,
                            "armed": armed,
                        }
                    )
        for pool in (
            ("primary", "reserve")
            if group == "history"
            else ("primary", "reserve", "recent")
        ):
            seq, flags = select(data, db, group, panel, pool)
            bounds = limits(group, pool)
            starts = (
                bounds[:-1] if panel == "ny" and group != "history" else [bounds[0]]
            )
            for i, t in enumerate(starts):
                for arm, keys, base in replay(db, book, seq, flags, t):
                    if arm not in ANCHORS:
                        continue
                    orders = [p for p in seq if p.key in keys]
                    for mode, revised in updated.items():
                        runs = restrict(db, revised, orders, t, base)
                        for c, r in runs.items():
                            tag = {
                                "group": group,
                                "panel": panel,
                                "pool": pool,
                                "arm": arm,
                                "mode": mode,
                                "fee": c[0],
                                "extra": c[1],
                            }
                            delta = changes(
                                base[c], r, tag, None if i else out["delta"]
                            )
                            out["accounts"].append(
                                dict(
                                    **tag,
                                    start=iso(t),
                                    end=iso(bounds[-1]),
                                    **r.v,
                                    **delta,
                                )
                            )
                            if len(starts) > 1:
                                out["restart"].extend(
                                    windows(
                                        r.t, r.nav, list(r.tx.values()), tag, starts, i
                                    )
                                )
                            if i:
                                continue
                            out["trades"].extend(details(tag, db, revised, r))
                            pages = list(segments(r, tag, bounds))
                            same(fsum(x["net"] for x in pages), r.v["net"])
                            out["monthly"].extend(pages)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def run(root, fit, dest, expected=None):
    extension()
    out = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        tasks = [pool.submit(work, root, fit, *job) for job in JOBS]
        for task in tasks:
            for name, z in task.result().items():
                out[name].extend(z)
    dest.mkdir()
    for name, z in sorted(out.items()):
        export(dest / (name + ".csv"), z)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
