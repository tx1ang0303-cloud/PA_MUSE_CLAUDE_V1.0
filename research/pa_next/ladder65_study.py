"""PA65. Capped two-stage admissions and prospective conditional runner protection."""

import sys
from collections import defaultdict
from math import fsum, isfinite
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from basis_study import compare
from chain_study import iso
from cohort_study import allocate, baseline, replay, signals
from cohort_tail import bound, revise
from compare import loadcsv
from equity_paths import changes
from equity_study import details
from ladder65_geometry import manifest
from older_study import limits, segments
from pair_review import idx
from probe_study import windows
from quota_check import check_state
from quota_stream import reconcile, stream
from rotate_study import ledger, panel_data, parallel
from runner_ledger import Valuation
from verify_minute import require, same

PRIOR = ("dual", "either", "quintile", "shape")
NEW = ("room", "path", "durable", "vote", "rank")
VETO = ("veto_path", "veto_durable")
TAILS = ("always", "weak", "unsure")
PRIMARY = ("base", *PRIOR, *NEW, *VETO)


def allow(x, m, arm):
    if (
        arm not in NEW
        or x["key"] != m["key"]
        or int(x["stamp"]) != int(m["stamp"])
        or int(x["pattern"]) != 1
        or int(x["n"]) != int(m["n"])
    ):
        raise ValueError("mismatched historic projection")
    if int(x["n"]) < 15:
        return False
    return (
        bool(int(m[arm]))
        if arm in ("room", "path", "durable")
        else bool(int(m["path"]) and int(x["either" if arm == "vote" else "quintile"]))
    )


def priority(r):
    v, k, n, j = float(r["trimmed"]), float(r["risk"]), int(r["n"]), int(r["stops"])
    base, rank = float(r["pressure"]), int(r["rank"])
    if not (
        15 <= n <= 20
        and 0 <= j <= n
        and 1 <= rank <= 24
        and 0 < k < base
        and isfinite(base)
        and isfinite(v)
    ):
        raise ValueError("invalid ranking")
    return (-v * k / base, j / n, rank, r["key"])


def load_data(root, paths, group, panel):
    scores, paths = paths
    db, folder = panel_data(root, group, panel)
    seq, s = signals(db, loadcsv(scores / "calls.csv"), group, panel)
    metrics = idx(loadcsv(paths / "plans.csv"), "key")
    for p in seq:
        r = metrics[p.key]
        for f in ("symbol", "market", "rank", "stamp", "family", "n"):
            require(r[f] == s[p.key][f])
        require(p.end == int(r["stamp"]) and int(r["side"]) == p.side)
    return db, folder, seq, s, metrics


def choose(db, book, seq, s, m, t, mode, arm, base):
    if mode not in ("main", "wide"):
        raise ValueError("invalid pool")
    if arm in PRIOR:
        return replay(db, book, seq, s, t, mode, arm)
    if arm in NEW:
        block = [
            p
            for p in seq
            if p.end >= t
            and (mode == "wide" or int(s[p.key]["rank"]) <= 12)
            and allow(s[p.key], m[p.key], arm)
        ]
        return allocate(db, book, block, s, t, mode, lambda p: priority(m[p.key]))
    if mode != "main":
        raise ValueError("no wide parent")
    if arm == "base":
        return base, []
    if arm not in VETO:
        raise ValueError("unknown admission")
    field = arm.removeprefix("veto_")
    part = [p for p in seq if p.key in base[14, 0].bids and int(m[p.key][field])]
    state = stream(db, book, part, t, {c: a.bids for c, a in base.items()}, "reserve")
    check_state(db, book, state)
    results = reconcile(db, book, part, t, state)
    for c, r in results.items():
        require(
            r.tx.keys() <= base[c].tx.keys()
            and all(x["qty"] <= base[c].tx[k]["qty"] for k, x in r.tx.items())
        )
    return results, []


def runners(db, book, seq, s, m, tag, records):
    keys = {p.key for p in seq if int(s[p.key]["rank"]) <= 12}
    allclose = revise(
        db, book, seq, s, "cohort_close", tag, records, eligible_keys=keys
    )
    result = {"always": allclose}
    for mode in ("weak", "unsure"):
        bank = {
            k: (e if int(m[k][mode]) else book.bank["halves"][k])
            for k, e in allclose.bank["halves"].items()
        }
        result[mode] = Valuation(book.tape, {"halves": bank})
    return result


def stats(r, ref):
    bigger = 0
    back = lost = 0.0
    for k, x in r.tx.items():
        old = ref.tx.get(k, {})
        inc = max(0.0, min(0.0, old.get("net", 0.0)) - x["net"])
        bigger += int(inc > 1e-8)
        lost += inc
        back += max(0.0, x["giveback"] - old.get("giveback", 0.0))
    return {
        "shift": r.v["net"] - ref.v["net"],
        "larger": bigger,
        "lost": lost,
        "more_back": back,
    }


def index(x):
    return x["pool"], x["arm"], x["mode"], x["start"], int(x["fee"]), int(x["extra"])


def record(out, db, book, tag, s, runs, base, origin, bounds, starts, i, verify):
    t = starts[i]
    for c, r in runs.items():
        fields = dict(**tag, fee=c[0], extra=c[1])
        old = origin[c]
        delta = [] if not i else None
        if tag["mode"] in TAILS:
            d = changes(old, r, fields, delta)
            if delta:
                out["exits"].extend(delta)
        else:
            d = compare(old, r, fields, delta)
            if delta:
                out["delta"].extend(delta)
        diff = stats(r, old)
        same(d["larger"], diff["larger"])
        same(d["lost"], diff["lost"])
        if tag["mode"] in TAILS:
            same(d["more_back"], diff["more_back"])
        ctrl = stats(r, base[c])
        row = dict(
            **fields,
            start=iso(t),
            end=iso(bounds[-1]),
            **r.v,
            **ctrl,
            origin=old.v["net"],
            origin_back=old.v["giveback"],
            origin_debit=old.v["debit"],
            own_shift=diff["shift"],
            own_larger=diff["larger"],
            own_back=diff["more_back"],
            new_fills=len(r.tx.keys() - old.tx.keys()),
            removed=len(old.tx.keys() - r.tx.keys()),
        )
        if index(row) in verify:
            prior = verify.pop(index(row))
            for k in (
                "n",
                "stock",
                "orders",
                "slots",
                "first",
                "second",
                "flips",
                "net",
                "debit",
                "dd",
                "giveback",
            ):
                same(prior[k], row[k])
        out["accounts"].append(row)
        if len(starts) > 1:
            out["restart"].extend(
                windows(r.t, r.nav, list(r.tx.values()), fields, starts, i)
            )
        if i:
            continue
        out["trades"].extend(
            dict(**x, rank=s[x["key"]]["rank"]) for x in details(fields, db, book, r)
        )
        blocks = list(segments(r, fields, bounds))
        same(fsum(x["net"] for x in blocks), r.v["net"])
        out["monthly"].extend(blocks)


def work(root, paths, group, panel):
    db, folder, seq, s, m = load_data(root, paths, group, panel)
    prior = [
        r
        for r in loadcsv(root / "parent64.csv")
        if r["group"] == group and r["panel"] == panel
    ]
    verify = {index(r): r for r in prior}
    require(len(verify) == len(prior) > 0)
    out = defaultdict(list)
    tag = {"group": group, "panel": panel}
    with StudyTape(folder) as tape:
        book = ledger(root, db, tape, group)
        exits = runners(db, book, seq, s, m, tag, out["locks"])
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = (
                bounds[:-1] if panel == "ny" and group != "history" else [bounds[0]]
            )
            for i, t in enumerate(starts):
                base = baseline(db, book, seq, s, t)
                for mode in ("main", "wide"):
                    for arm in PRIMARY if mode == "main" else (*PRIOR, *NEW):
                        fields = dict(**tag, pool=pool, arm=arm)
                        runs, log = choose(db, book, seq, s, m, t, mode, arm, base)
                        if not i:
                            out["trace"].extend(
                                dict(
                                    **fields,
                                    mode=mode,
                                    **x,
                                    entered=int(x["key"] in runs[14, 0].tx),
                                )
                                for x in log
                            )
                        record(
                            out,
                            db,
                            book,
                            dict(**fields, mode=mode),
                            s,
                            runs,
                            base,
                            base,
                            bounds,
                            starts,
                            i,
                            verify,
                        )
                        if mode == "wide":
                            continue
                        for name, bk in exits.items():
                            revised = bound(db, bk, seq, t, runs, arm)
                            record(
                                out,
                                db,
                                bk,
                                dict(**fields, mode=name),
                                s,
                                revised,
                                base,
                                runs,
                                bounds,
                                starts,
                                i,
                                verify,
                            )
    require(not verify)
    print(group, panel, len(out["accounts"]), flush=True)
    return dict(out)


def run(root, scores, paths, dest, expected=None):
    manifest()
    parallel(root, (scores, paths), dest, work)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
