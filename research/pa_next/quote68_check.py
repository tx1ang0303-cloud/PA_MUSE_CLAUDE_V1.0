"""Independent PA68 limit, fill, admission, lot and cash reconstruction."""

import csv
import sys
from collections import defaultdict
from decimal import Decimal as D
from itertools import groupby
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from cash67_check import audit, batches, index
from cash67_engine import simulate
from chain_study import iso
from cohort_check import omit
from compare import export, loadcsv
from cushion_panel import at
from ladder65_study import load_data, stats
from older_study import limits
from proof66_batch import books
from proof66_check import oracle
from quote68_price import make, manifest
from rotate_study import panel_data
from verify_minute import require, same


def allowed(p, px, policy):
    """Substitute the proposed entry into the two net cash flows."""
    d = p.side
    stop, a, b = (D(str(x)) for x in (p.stop, p.partial, p.entry))
    if not d * stop < d * px <= d * b:
        return False
    if policy == "gate" and px != b:
        return False
    if policy == "gap":
        stop -= D(".02") * b * d

    def pnl(price, ex):
        return (price - px) * d - D(".0019") * px - ex * price

    enough = pnl(a, D(".0019")) + pnl(stop, D(".0024")) >= 0
    toll = pnl(b, D(".0024")) >= 0
    return toll if policy == "toll" else enough and (policy != "both" or toll)


def verify_tick(p, tick, px, policy):
    d = p.side
    tick = D(str(tick))
    if px is None:
        test = D(str(p.entry)) if policy == "gate" else D(str(p.stop)) + d * tick
        require(not allowed(p, test, policy))
        return
    price = D(str(px))
    require(
        price % tick == 0
        and allowed(p, price, policy)
        and not allowed(p, price + d * tick, policy)
    )


def verify_plan(r, p, tape):
    tick = D(tape.meta[p.symbol]["tickSz"])
    amount = D(r["quote"]) if r["quote"] else None
    verify_tick(p, tick, amount, r["policy"])
    if amount is None:
        require(r["why"] == "ineligible" and not int(r["hit"]))
        return
    rows = at(tape.prices("range", p.symbol)[0], p.end, p.expiry)
    method = "lag" if r["mode"] == "lag_guard" else "paid"
    _, arm, raw = oracle(p, tick, rows, method)
    require(int(r["old"]) == raw)
    hit = 0
    if raw:
        d = p.side
        for t, o, h, l, c, v in rows:
            if t < raw or v <= 0:
                continue
            if d * (o - p.partial) >= 0:
                break
            if d * (amount - D(str(l if d == 1 else h))) >= tick:
                hit = int(t)
                break
            if d * ((h if d == 1 else l) - p.partial) >= 0:
                break
    require(hit == int(r["hit"]))
    if hit:
        require(
            raw <= hit < int(r["end"])
            and arm <= hit < p.expiry
            and r["entry_px"] == r["quote"]
        )
        require(
            not (int(r["first"]) and int(r["trim"]))
            and p.side * (float(r["stop_end"]) - p.stop) >= 0
        )


def verify_quotes(root, study, out):
    for (group, panel), items in groupby(
        loadcsv(study / "quotes.csv"), lambda x: (x["group"], x["panel"])
    ):
        db, folder = panel_data(root, group, panel)
        counts = defaultdict(lambda: [0, 0, 0])
        with StudyTape(folder) as tape:
            for r in items:
                verify_plan(r, db.plans[r["key"]], tape)
                n = counts[r["mode"], r["policy"]]
                n[0] += 1
                n[1] += int(bool(int(r["hit"])))
                n[2] += int(int(r["hit"]) > int(r["old"]))
        for (mode, policy), (plans, hits, late) in counts.items():
            out["verified"].append(
                {
                    "group": group,
                    "panel": panel,
                    "mode": mode,
                    "policy": policy,
                    "plans": plans,
                    "hits": hits,
                    "late": late,
                }
            )


def check(root, source, out, expected):
    accounts = loadcsv(source / "accounts.csv")
    ids = [x["uid"] for x in accounts]
    require(len(set(ids)) == len(ids) == expected)
    trades = index(loadcsv(source / "trades.csv"))
    receipts = index(loadcsv(source / "settlements.csv"))
    with (source / "accepted.csv").open(encoding="utf-8-sig", newline="") as f:
        it = batches(csv.DictReader(f), ids)
        for (g, panel), items in groupby(accounts, lambda x: (x["group"], x["panel"])):
            db, folder = panel_data(root, g, panel)
            cache = {}
            with StudyTape(folder) as tape:
                for a in items:
                    uid = a["uid"]
                    tx = trades.pop(uid, [])
                    bids = audit(
                        a,
                        next(it),
                        tx,
                        receipts.pop(uid, []),
                        None,
                        db,
                        tape,
                        cache,
                        out,
                    )
                    if a["rule"] == "raw":
                        old = bids
                        base = uid.rsplit(":", 1)[0]
                        ref = {r["key"]: r for r in tx}
                    elif a["rule"].endswith("_cap"):
                        require(
                            base == uid.rsplit(":", 1)[0] and bids.keys() <= old.keys()
                        )
                        for k, r in bids.items():
                            require(
                                float(r["qty"]) <= float(old[k]["qty"])
                                and r["stamp"] == old[k]["stamp"]
                            )
                        for r in tx:
                            x = ref[r["key"]]
                            require(
                                int(r["entry_time"]) >= int(x["entry_time"])
                                and int(r["side"])
                                * (float(r["entry"]) - float(x["entry"]))
                                <= 0
                            )
                    elif a["rule"] in ("100", "200"):
                        require(
                            all(
                                float(x["qty"]) == int(a["rule"]) for x in bids.values()
                            )
                        )
            print("audited", source.name, g, panel, flush=True)
        require(next(it, None) is None and not trades and not receipts)


def challenge(root, scores, paths, signals, study, out):
    db, folder, seq, s, _ = load_data(root, (scores, paths), "aligned", "ny")
    references = {x["uid"]: x for x in loadcsv(study / "accounts.csv")}
    case = (14, 0)
    with StudyTape(folder) as tape:
        d, b = books(db, seq, "aligned", "ny", tape, signals)["paid_guard"]
        v, c, _ = make(d, b, seq, tape, "paid_guard", "half")
        for pool in ("primary", "recent"):
            t = limits("aligned", pool)[0]
            part = [p for p in seq if p.end >= t and int(s[p.key]["rank"]) <= 12]
            old, _ = simulate(d, b, part, t, case, "bridge")
            r, _ = simulate(
                v, c, [p for p in part if p.key in v.caps], t, case, "capped", old.bids
            )
            uid = f"aligned:ny:main:{pool}:paid_guard:14:0:{iso(t)}:half_cap"
            same(r.v["net"], references[uid]["net"])
            for kind, name, removed in omit(part, r.tx):
                # Replay the PA67 control too. Never reuse a future-sensitive old approval.
                prior = [p for p in part if p.key not in removed]
                parent, _ = simulate(d, b, prior, t, case, "bridge")
                result, _ = simulate(
                    v,
                    c,
                    [p for p in prior if p.key in v.caps],
                    t,
                    case,
                    "capped",
                    parent.bids,
                )
                require(not result.bids.keys() & removed)
                out["sensitivity"].append(
                    dict(
                        uid=uid,
                        kind=kind,
                        omitted=name,
                        **result.v,
                        **stats(result, parent),
                    )
                )


def run(root, scores, paths, signals, study, fixed, dest, expected=None):
    manifest()
    out = defaultdict(list)
    verify_quotes(root, study, out)
    check(root, study, out, 7920)
    check(root, fixed, out, 216)
    challenge(root, scores, paths, signals, study, out)
    dest.mkdir()
    for k, rows in sorted(out.items()):
        export(dest / (k + ".csv"), rows)
        print(k, len(rows))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
