"""PA67. Reconstruct settlements, mark-to-market returns and order ceilings from exports."""

import csv
import sys
from collections import defaultdict
from itertools import groupby
from math import fsum
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from cash67_engine import manifest, simulate
from chain_study import iso
from cohort_check import omit
from compare import export, loadcsv
from ladder65_study import load_data
from ladder65_study import stats as difference
from older_review import pnl, stats
from older_study import limits
from proof66_batch import books
from quota_check import schedule_events, stress
from quota_stream import CASES
from recent_inputs import END, SHIFT
from rotate_study import panel_data
from verify_minute import require, same


def index(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["uid"]].append(r)
    return grouped


def key(r):
    return r["uid"]


def batches(rows, ids):
    pending = iter(groupby(rows, key))
    uid, block = next(pending, (None, None))
    for a in ids:
        if a == uid:
            yield list(block)
            uid, block = next(pending, (None, None))
        else:
            yield []
    require(uid is None)


def trace(r, tape):
    ev = {n: int(r[n]) for n in ("entry_time", "exit_end", "first", "trim", "side")}
    ev.update(
        symbol=r["symbol"],
        entry=float(r["entry"]),
        half=float(r["first_px"]),
        trim_px=float(r["trim_px"]),
        final_px=float(r["final"]),
        reason=r["reason"],
    )
    events = defaultdict(list)
    schedule_events(tape, ev, float(r["qty"]), events)
    path = pnl(r, tape)
    return path, events


def bound(t, active, tx, db, tape, used, balance):
    free = []
    for k, r in active.items():
        if k not in tx:
            continue
        x = tx[k]
        if int(x["entry_time"]) >= t:
            continue
        half = int(x["first"]) or int(x["trim"])
        if half and half < t:
            continue
        p = db.plans[k]
        units = float(x["qty"]) * float(tape.meta[x["symbol"]]["ctVal"]) / 2
        cost = 0.0019 * p.partial * units
        gain = units * p.side * (p.partial - float(x["entry"])) - cost
        if gain > 500 - balance:
            free.append(
                max(0.0, (gain - (500 - balance)) / 2 - used + float(r["risk"]))
            )
    return min(free) if free else None


def audit(a, rows, trades, money, ctrl, db, tape, seen, out):
    uid = a["uid"]
    rule = a["rule"]
    fee, extra = int(a["fee"]), int(a["extra"])
    active = {}
    tx = {r["key"]: r for r in trades}
    orders = {r["key"]: r for r in rows}
    require(
        int(a["n"]) == len(tx) == len(trades)
        and len(rows) == int(a["orders"]) == len(orders)
        and set(tx) == {k for k, r in orders.items() if int(r["hit"])}
    )
    if rule == "capped":
        require(
            not int(a["larger"]) and not int(a["new"]) and float(a["more_back"]) < 1e-8
        )
        for k, r in orders.items():
            require(
                r["stamp"] == ctrl[k]["stamp"]
                and float(r["qty"]) <= float(ctrl[k]["qty"])
            )
    path = defaultdict(list)
    events = defaultdict(list)
    volume = charges = positive = 0.0
    for k, r in tx.items():
        item = tuple(
            r[n]
            for n in [
                "key",
                "side",
                "qty",
                "entry_time",
                "exit_end",
                "first",
                "trim",
                "first_px",
                "trim_px",
                "final",
                "entry",
                "original",
                "stop",
                "reason",
                "net",
                "peak",
                "back",
                "stress",
                "next_qty",
                "next_stress",
                "fee",
                "extra",
            ]
        )
        if item not in seen:
            seen[item] = trace(r, tape)
        mark, changes = seen[item]
        for stamp, x in mark.items():
            path[stamp].append(x)
        net = []
        for stamp, items in changes.items():
            for gross, notional, stop in items:
                cost = (notional * fee + stop * extra) / 10000
                charges += cost
                volume += notional
                events[stamp].append(gross - cost)
                net.append(gross - cost)
        same(fsum(net), r["net"])
        positive += float(r["net"]) > 1e-8
        same(r["qty"], orders[k]["qty"])
        same(r["stress"], orders[k]["risk"])
        require(r["exit_end"] == orders[k]["until"])
    net, dd = stats(path, 0, END)
    same(net, a["net"])
    same(dd, a["dd"])
    same(fsum(float(x["back"]) for x in trades), a["giveback"])
    same(fsum(min(0.0, float(x["net"])) for x in trades), a["debit"])
    receipts = {int(r["stamp"]): r for r in money}
    require(events.keys() == receipts.keys() and len(money) == len(receipts))
    cash = peak = opening = 500.0
    session = -1
    bad = 0
    depth = 0.0
    groups = {t: list(g) for t, g in groupby(rows, lambda x: int(x["stamp"]))}
    for t in sorted(events.keys() | groups.keys()):
        day = (t + 28800) // 86400
        if day != session:
            opening = cash
            session = day
            frozen = False
        delta = fsum(events.get(t, []))
        cash += delta
        peak = max(cash, peak)
        floor = 493.75 if peak <= 500 else (peak + 500) * 0.5
        frozen |= cash <= opening * 0.9925
        if t in events:
            for name, v in zip(
                ("delta", "balance", "high", "floor"),
                (delta, cash, peak, floor),
                strict=True,
            ):
                same(receipts[t][name], v)
            bad += cash + 1e-8 < floor
            depth = max(depth, floor - cash)
        if t not in groups:
            continue
        active = {k: r for k, r in active.items() if int(r["until"]) > t}
        used = fsum(float(x["risk"]) for x in active.values())
        room = min(cash / 80, cash - floor) - used
        block = groups[t]
        cap = (
            bound(t, active, tx, db, tape, used, cash)
            if peak <= 500 and rule not in ("joint", "realized")
            else None
        )
        added = fsum(float(x["risk"]) for x in block)
        require(not frozen and len(active) + len(block) <= 5 and added <= room + 1e-8)
        if cap is not None:
            require(added <= cap + 1e-8)
        for r in block:
            k = r["key"]
            p = db.plans[k]
            spec = tape.meta[p.symbol]
            require(
                p.end == t < int(r["until"])
                and p.symbol == r["symbol"]
                and int(r["held"]) == len(active)
            )
            q = float(r["qty"])
            risk = stress(p, spec, q)
            same(risk, r["risk"])
            same(used, r["used"])
            same(stress(p, spec, float(r["pair"])), r["pair_risk"])
            slots = min(5 - len(active), int(r["nblock"]))
            each = min(cash / 400, room / slots)
            require(0 < risk <= each + 1e-8 and risk <= float(r["each"]) + 1e-8)
            if rule != "joint":
                for f, x in zip(
                    ("balance", "peak", "floor", "slack", "each"),
                    (cash, peak, floor, room, each),
                    strict=True,
                ):
                    same(r[f], x)
                if cap is None:
                    require(not r["bridge"])
                else:
                    same(cap, r["bridge"])
                    require(risk <= cap / slots + 1e-8)
                unit = q * float(spec["ctVal"]) * 0.5
                e = p.entry * (1 + p.side / 2000)
                projected = cash - 500 - 0.0038 * unit * e
                for name, target in (("first", p.partial), ("full", p.target)):
                    projected += unit * ((target - e) * p.side - 0.0019 * target)
                    same(projected / 2, r[name + "_space"])
                    if rule == name and peak <= 500:
                        require(projected / 2 + 1e-8 >= float(r["pair_risk"]))
            if (
                a["group"] == "aligned"
                and a["arm"] == "main"
                and a["mode"] == "paid_guard"
                and a["start"] == iso(limits("aligned", a["pool"])[0])
            ):
                nxt = q + 2 * float(spec["lotSz"])
                after = stress(p, spec, nxt)
                out["increments"].append(
                    {
                        "uid": uid,
                        "key": k,
                        "symbol": p.symbol,
                        "hit": int(k in tx),
                        "qty": q,
                        "next_qty": nxt,
                        "each": float(r["each"]),
                        "risk": risk,
                        "next_risk": after,
                        "over": int(after > float(r["each"]) + 1e-8),
                    }
                )
                if k not in tx:
                    continue
                same(after, tx[k]["next_stress"])
                value = q * float(spec["ctVal"]) * float(tx[k]["entry"])
                for mult in (1, 2, 5, 10):
                    out["leverage"].append(
                        {
                            "uid": uid,
                            "key": k,
                            "symbol": p.symbol,
                            "multiple": mult,
                            "qty": q,
                            "notional": value,
                            "margin_example": value / mult,
                            "unchanged": float(tx[k]["net"]),
                            "scaled_qty": q * mult,
                            "scaled_pressure": risk * mult,
                            "single": cash / 400,
                            "over_single": int(risk * mult > cash / 400 + 1e-8),
                            "over_each": int(risk * mult > float(r["each"]) + 1e-8),
                        }
                    )
        active.update((x["key"], x) for x in block)
    same(net, cash - 500)
    same(depth, a["depth"])
    require(bad == int(a["under"]) == int(a["breaches"]))
    out["audit"].append(
        {
            "uid": uid,
            "orders": len(rows),
            "fills": len(tx),
            "positive": int(positive),
            "turnover": volume,
            "fees": charges,
            "net": net,
            "dd": dd,
            "depth": depth,
        }
    )
    return orders


def verify(root, study, out):
    aa = loadcsv(study / "accounts.csv")
    ids = list(map(key, aa))
    require(len(set(ids)) == len(ids) == 7200)
    al = index(loadcsv(study / "trades.csv"))
    settled = index(loadcsv(study / "settlements.csv"))
    with (study / "accepted.csv").open(encoding="utf-8-sig", newline="") as f:
        it = batches(csv.DictReader(f), ids)
        for (g, panel), items in groupby(aa, lambda x: (x["group"], x["panel"])):
            db, folder = panel_data(root, g, panel)
            cache = {}
            parents = {}
            with StudyTape(folder) as tape:
                for a in items:
                    uid = key(a)
                    base = uid.rsplit(":", 1)[0]
                    bids = audit(
                        a,
                        next(it),
                        al.pop(uid, []),
                        settled.pop(uid, []),
                        parents.get(base),
                        db,
                        tape,
                        cache,
                        out,
                    )
                    if a["rule"] == "joint":
                        parents[base] = bids
                    if a["rule"] == "full":
                        del parents[base]
            require(not parents)
            print("verified", g, panel, flush=True)
        require(next(it, None) is None and not al and not settled)


def challenge(root, scores, paths, fills, study, out):
    base = {key(x): x for x in loadcsv(study / "accounts.csv")}
    for group in ("history", "aligned"):
        panel = "ny"
        db, folder, seq, s, _ = load_data(root, (scores, paths), group, panel)
        with StudyTape(folder) as tape:
            views = books(db, seq, group, panel, tape, fills)
            for pool in ("primary", "recent") if group == "aligned" else ("primary",):
                t = limits(group, pool)[0]
                for n in (12, 24):
                    arm = "main" if n == 12 else "wide"
                    part = [p for p in seq if p.end >= t and int(s[p.key]["rank"]) <= n]
                    for mode, (source, book) in views.items():
                        for rule in ("bridge", "first", "full"):
                            for case in CASES:
                                uid = ":".join(
                                    (
                                        group,
                                        panel,
                                        arm,
                                        pool,
                                        mode,
                                        str(case[0]),
                                        str(case[1]),
                                        iso(t),
                                        rule,
                                    )
                                )
                                ref = base[uid]
                                r, log = simulate(
                                    source, book, part, t, case, rule, serial=True
                                )
                                require(
                                    all(
                                        x["held"] == 0
                                        for x in log.rows
                                        if x["peak"] <= 500 and x["qty"]
                                    )
                                )
                                zero = [
                                    x["stamp"]
                                    for x in log.rows
                                    if x["peak"] <= 500 and x["qty"]
                                ]
                                require(len(zero) == len(set(zero)))
                                out["serial"].append(
                                    dict(
                                        uid=uid,
                                        skipped=sum(
                                            x["why"] == "serial" for x in log.rows
                                        ),
                                        old=float(ref["net"]),
                                        was=int(ref["breaches"]),
                                        **r.v,
                                    )
                                )
                                if (
                                    case != (14, 0)
                                    or arm != "main"
                                    or group != "aligned"
                                    or mode not in ("paid", "paid_guard")
                                ):
                                    continue
                                old, _ = simulate(source, book, part, t, case, rule)
                                same(old.v["net"], ref["net"])
                                for kind, name, removed in omit(part, old.tx):
                                    sub = [p for p in part if p.key not in removed]
                                    result, _ = simulate(
                                        source, book, sub, t, case, rule
                                    )
                                    require(not result.bids.keys() & removed)
                                    out["sensitivity"].append(
                                        dict(
                                            uid=uid,
                                            kind=kind,
                                            omitted=name,
                                            **result.v,
                                            **difference(result, old),
                                        )
                                    )
                                if pool != "primary":
                                    continue
                                before = {
                                    k: v for k, v in old.bids.items() if v[0] < SHIFT
                                }
                                for switch in ("adverse", "relief"):
                                    result, _ = simulate(
                                        source, book, part, t, case, rule, switch=switch
                                    )
                                    require(
                                        {
                                            k: v
                                            for k, v in result.bids.items()
                                            if v[0] < SHIFT
                                        }
                                        == before
                                    )
                                    out["switches"].append(
                                        dict(
                                            uid=uid,
                                            switch=switch,
                                            prefix=len(before),
                                            **result.v,
                                            **difference(result, old),
                                        )
                                    )


def run(root, scores, paths, fills, study, dest, expected=None):
    manifest()
    out = defaultdict(list)
    verify(root, study, out)
    challenge(root, scores, paths, fills, study, out)
    dest.mkdir()
    for name, z in sorted(out.items()):
        export(dest / (name + ".csv"), z)
        print(name, len(z), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
