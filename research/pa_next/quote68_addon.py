"""PA68 supplemental ceilings and next-minute stop checks. Not a blind sample."""

import sys
from collections import defaultdict
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from cash67_engine import simulate
from cash67_study import record
from compare import export, loadcsv
from ladder65_study import load_data, stats
from older_study import limits
from proof66_batch import books
from quota_stream import CASES
from quote68_check import check
from quote68_lock import guarded
from quote68_price import Reserved, make, manifest
from quote68_size import lot
from quote68_study import PANELS, pair
from verify_minute import require, same

OPTIONS = (
    "raw",
    "half_cap",
    "limit100_cap",
    "limit200_cap",
    "tick_cap",
    "tick_half_cap",
    "tick_delta_cap",
)


def ceiling(db, book, bids, n):
    z = {}
    for k, (t, v, q) in bids.items():
        p = db.plans[k]
        grid, _, limit = lot(p, book.tape.meta[p.symbol], n)
        if q <= n:
            z[k] = (t, v, q)
        elif grid:
            z[k] = (t, min(v, limit), n)
    return z


def work(root, scores, paths, fills, refs, group, panel, out):
    db, folder, seq, s, _ = load_data(root, (scores, paths), group, panel)
    mode = "paid_guard"
    with StudyTape(folder) as tape:
        v, b = books(db, seq, group, panel, tape, fills)[mode]
        a, h, _ = make(v, b, seq, tape, mode, "half")
        ident = {"group": group, "panel": panel}
        base_tick = guarded(v, b, "original", ident, out)
        alt_tick = guarded(a, h, "improved", ident, out)
        change_only = Reserved(
            tape,
            {
                "halves": {
                    k: (
                        alt_tick.bank["halves"][k]
                        if e["entry"] != v.plans[k].entry
                        else e
                    )
                    for k, e in h.bank["halves"].items()
                }
            },
            a.plans,
        )
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = bounds[:-1] if group == "aligned" else bounds[:1]
            for arm in ("main", "wide"):
                for i, t in enumerate(starts):
                    if i and arm == "wide":
                        break
                    part = [
                        p
                        for p in seq
                        if p.end >= t
                        and int(s[p.key]["rank"]) <= (12 if arm == "main" else 24)
                    ]
                    for case in CASES:
                        tag = dict(
                            **ident,
                            pool=pool,
                            mode=mode,
                            arm=arm,
                            fee=case[0],
                            extra=case[1],
                        )
                        parent = half = None
                        for rule in OPTIONS:
                            modified = rule in (
                                "half_cap",
                                "tick_half_cap",
                                "tick_delta_cap",
                            )
                            d = a if modified else v
                            book = {
                                "tick_cap": base_tick,
                                "tick_half_cap": alt_tick,
                                "tick_delta_cap": change_only,
                            }.get(rule, h if modified else b)
                            prior = (
                                half
                                if rule in ("tick_half_cap", "tick_delta_cap")
                                else parent
                            )
                            admitted = None if prior is None else prior.bids
                            if rule.startswith("limit"):
                                n = int(rule[5:8])
                                admitted = ceiling(v, b, admitted, n)
                            r, state = simulate(
                                d,
                                book,
                                [p for p in part if p.key in d.pending],
                                t,
                                case,
                                "bridge" if admitted is None else "capped",
                                admitted,
                            )
                            if rule == "raw":
                                parent = r
                            if rule == "half_cap":
                                half = r
                            if rule.startswith("limit"):
                                require(all(q <= n for _, _, q in r.bids.values()))
                            record(
                                out,
                                tag,
                                d,
                                book,
                                r,
                                state,
                                parent,
                                rule,
                                t,
                                bounds,
                                starts,
                                i,
                            )
                            item = out["accounts"][-1]
                            item.update(pair(r, parent, True))
                            peer = prior or parent
                            pair(r, peer, True)
                            item.update(
                                {"peer_" + k: x for k, x in stats(r, peer).items()}
                            )
                            if rule in ("raw", "half_cap"):
                                ref = refs.pop(item["uid"])
                                for f, x in r.v.items():
                                    same(x, ref[f])
                            if not i and case == (14, 0):
                                for k, y in sorted(parent.tx.items()):
                                    x = r.tx.get(k)
                                    out["pairs"].append(
                                        {
                                            "uid": item["uid"],
                                            "key": k,
                                            "symbol": y["symbol"],
                                            "old_qty": y["qty"],
                                            "qty": x["qty"] if x else 0,
                                            "old_net": y["net"],
                                            "net": x["net"] if x else 0,
                                            "old_back": y["giveback"],
                                            "back": x["giveback"] if x else 0,
                                            "original": y["entry"],
                                            "entry": x["entry"] if x else None,
                                            "old_end": y["exit_end"],
                                            "end": x["exit_end"] if x else None,
                                        }
                                    )
    print(group, panel, flush=True)


def run(root, scores, paths, signals, study, dest, expected=None):
    manifest()
    refs = {
        x["uid"]: x
        for x in loadcsv(study / "accounts.csv")
        if x["mode"] == "paid_guard" and x["rule"] in ("raw", "half_cap")
    }
    require(len(refs) == 480)
    out = defaultdict(list)
    for group, panel in PANELS:
        work(root, scores, paths, signals, refs, group, panel, out)
    require(not refs and len(out["accounts"]) == 1680)
    dest.mkdir()
    for name, rows in sorted(out.items()):
        export(dest / (name + ".csv"), rows)
    audit = defaultdict(list)
    check(root, dest, audit, 1680)
    export(dest / "audit.csv", audit["audit"])
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
