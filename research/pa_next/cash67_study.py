"""PA67. Same historical orders, independently settled cash and contingent limits."""

import sys
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from cash67_engine import RULES, manifest, simulate
from chain_study import iso
from compare import loadcsv
from equity_study import details
from ladder65_study import load_data, stats
from older_study import limits, segments
from probe_study import windows
from proof66_batch import VARIANTS, batch, books
from rotate_study import parallel
from verify_minute import require, same


def signature(row):
    return tuple(
        str(row[n])
        for n in ["group", "panel", "arm", "pool", "mode", "fee", "extra", "start"]
    )


def timeline(out, r, uid):
    events = defaultdict(list)
    for k, items in r.prices.items():
        for stamp, kind, value in items.cash:
            events[stamp].append((k, kind, value))
    high = balance = 500.0
    depth = 0.0
    breaches = 0
    for stamp, z in sorted(events.items()):
        delta = fsum(v for _, _, v in z)
        balance += delta
        high = max(high, balance)
        floor = 500 + (high - 500) / 2 if high > 500 else 493.75
        breaches += balance + 1e-8 < floor
        depth = max(depth, floor - balance)
        out["settlements"].append(
            {
                "uid": uid,
                "stamp": stamp,
                "delta": delta,
                "balance": balance,
                "high": high,
                "floor": floor,
                "items": " ".join(f"{r.tx[k]['symbol']}/{kind}" for k, kind, _ in z),
            }
        )
    same(balance, 500 + r.v["net"])
    return {"under": breaches, "depth": depth, "cash_back": high - balance}


def record(out, fields, vdb, vbook, r, state, old, rule, t, bounds, starts, i):
    uid = ":".join((*signature(dict(**fields, start=iso(t))), rule))
    tag = dict(**fields, rule=rule, uid=uid)
    outcome = timeline(out, r, uid)
    counts = Counter(z["why"] for z in state.rows)
    require(counts["ok"] == len(r.bids))
    out["accounts"].append(
        dict(
            **tag,
            start=iso(t),
            end=iso(bounds[-1]),
            **r.v,
            **outcome,
            **stats(r, old),
            new=len(r.tx.keys() - old.tx.keys()),
            removed=len(old.tx.keys() - r.tx.keys()),
            old=old.v["net"],
            old_n=old.v["n"],
            old_back=old.v["giveback"],
            old_debit=old.v["debit"],
            blocked=counts["target_space"],
            overlap=counts["overlap"],
            band=counts["band"],
            insufficient=counts["floor"],
            proposals=len(state.rows),
        )
    )
    if len(starts) > 1 and fields["arm"] == "main":
        out["restart"].extend(windows(r.t, r.nav, list(r.tx.values()), tag, starts, i))
    out["trades"].extend(details(tag, vdb, vbook, r))
    if not i:
        month = list(segments(r, tag, bounds))
        same(fsum(x["net"] for x in month), r.v["net"])
        out["monthly"].extend(month)
    log = (
        not i
        and (fields["fee"], fields["extra"]) in ((14, 0), (19, 5))
        and fields["panel"] == "ny"
    )
    for z in state.rows:
        k = z["key"]
        bid = k in r.bids
        if not (log or bid):
            continue
        p = vdb.plans[k]
        end = (
            (r.tx[k]["exit_end"] if k in r.tx else vdb.pending[k].release) if bid else 0
        )
        a = dict(
            uid=uid,
            **{
                f: z.get(f)
                for f in [
                    "stamp",
                    "key",
                    "symbol",
                    "qty",
                    "risk",
                    "why",
                    "held",
                    "used",
                    "nblock",
                    "slots",
                    "each",
                    "balance",
                    "peak",
                    "floor",
                    "slack",
                    "pair",
                    "pair_risk",
                    "bridge",
                    "proposed",
                    "first_space",
                    "full_space",
                    "unsold",
                ]
            },
            hit=int(k in r.tx),
            until=end,
            partial=p.partial,
            target=p.target,
            planned=p.entry,
            direction=p.side,
            stop=p.stop,
        )
        if log:
            out["decisions"].append(a)
        if bid:
            same(z["qty"], r.bids[k][2])
            out["accepted"].append(a)


def work(root, paths, group, panel):
    if group not in ("history", "aligned", "original") or (
        group == "original" and panel == "ny"
    ):
        return {}
    scores, projected, fills = paths
    db, folder, seq, s, _ = load_data(root, (scores, projected), group, panel)
    parent = {
        signature(x): x
        for x in loadcsv(root / "parent66.csv")
        if x["group"] == group and x["panel"] == panel
    }
    out = defaultdict(list)
    with StudyTape(folder) as tape:
        views = books(db, seq, group, panel, tape, fills)
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = bounds[:-1] if group == "aligned" else bounds[:1]
            for n in (12, 24):
                arm = "main" if n == 12 else "wide"
                for i, t in enumerate(starts):
                    if i and n == 24:
                        break
                    part = [p for p in seq if p.end >= t and int(s[p.key]["rank"]) <= n]
                    for mode in VARIANTS:
                        vdb, vbook = views[mode]
                        runs, state = batch(vdb, vbook, part, t)
                        for c, base in runs.items():
                            fields = {
                                "group": group,
                                "panel": panel,
                                "arm": arm,
                                "pool": pool,
                                "mode": mode,
                                "fee": c[0],
                                "extra": c[1],
                            }
                            control = parent.pop(
                                signature(dict(**fields, start=iso(t)))
                            )
                            for k, value in base.v.items():
                                same(value, control[k])
                            record(
                                out,
                                fields,
                                vdb,
                                vbook,
                                base,
                                state,
                                base,
                                "joint",
                                t,
                                bounds,
                                starts,
                                i,
                            )
                            for rule in RULES:
                                r, stream = simulate(
                                    vdb,
                                    vbook,
                                    part,
                                    t,
                                    c,
                                    rule,
                                    base.bids if rule == "capped" else None,
                                )
                                record(
                                    out,
                                    fields,
                                    vdb,
                                    vbook,
                                    r,
                                    stream,
                                    base,
                                    rule,
                                    t,
                                    bounds,
                                    starts,
                                    i,
                                )
                    if group == "aligned":
                        print(pool, arm, i, flush=True)
    require(not parent)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def run(root, scores, paths, fills, dest, expected=None):
    manifest()
    parallel(root, (scores, paths, fills), dest, work)
    require(len(loadcsv(dest / "accounts.csv")) == 7200)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
