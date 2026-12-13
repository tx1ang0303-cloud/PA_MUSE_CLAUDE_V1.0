"""PA65. Independently verify the projections, fills, audit trail and fragility."""

import sys
from collections import defaultdict
from decimal import Decimal as D
from math import fsum
from pathlib import Path

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from cohort_check import omit, refit, validate_edit
from cohort_study import baseline
from compare import export, loadcsv
from equity_check import audit
from ladder65_geometry import datasets, manifest
from ladder65_study import NEW, PRIMARY, choose, load_data, stats
from older_archive import sessions
from older_study import limits
from opening_range import calendar
from pair_review import idx
from quota_check import check_state, stress
from quota_stream import least_pair, reconcile, stream
from rotate_study import ledger, panel_data, parallel
from verify_minute import require, same


def periods(name, t):
    if name == "extra":
        start = t % 86400
        require(start in (0, 7 * 3600))
        return 23400, [(t - j * 86400, t - j * 86400 + 23400) for j in range(20, 0, -1)]
    rows = dict(sessions() if name == "early" else calendar())
    before = sorted((a, b) for a, b in rows.items() if b <= t)
    return rows[t] - t, before[-20:]


def payoff(p, r, x):
    """Independent time-of-first-crossing check. Compare ratios before rounding."""
    n = len(x)
    d = p.side
    s, e, a, b, l = (D(r[k]) for k in ("stop", "entry", "one", "two", "flat"))
    base = D(str(x[0, 1]))

    def value(v):
        return d * D(str(p.entry)) * D(str(v))

    bad = [value(z) for z in x[:, 3 if d > 0 else 2]]
    good = [value(z) for z in x[:, 2 if d > 0 else 3]]

    def hit(target):
        return next((i for i, y in enumerate(good) if y >= d * base * target), n)

    i1, i2 = hit(a), hit(b)
    end = next(
        (i for i, y in enumerate(bad) if y <= d * base * (s if i <= i1 else l)), n
    )
    first = i1 < end
    second = i2 < end
    if second:
        exit = b
        why = "target"
    elif end < n:
        boundary = l if first else s
        px = value(x[end, 1])
        gap = px < d * base * boundary
        exit = d * px / base if gap else boundary
        why = "gap" if gap else "stop"
    else:
        exit = d * value(x[-1, 4]) / base
        why = "end"

    def pnl(y, stop):
        return (y * (d * 10000 - 19 - 5 * int(stop)) - e * (d * 10000 + 19)) / 10000

    risk = -pnl(s, True)
    part = pnl(a, False)
    tail = pnl(exit, why in ("stop", "gap"))
    return (
        int(first),
        int(second),
        why,
        float(((part + tail) / 2 if first else tail) / risk),
        float((tail - part) / risk) if first else None,
    )


def check_plan(p, r, raw, spec, t, name, samples):
    d = p.side
    tick = D(str(spec["tickSz"]))
    e, s, a, b, l = (D(r[k]) for k in ("entry", "stop", "one", "two", "flat"))
    require(s == D(str(p.stop)) and a == D(str(p.partial)) and b == D(str(p.target)))
    require(
        e % tick == l % tick == 0
        and 0 <= d * (D(str(p.entry * (1 + d * 0.0005))) - e) < tick
    )
    start = e * (10000 * d + 19)
    out = 10000 * d - 24
    require(l * out >= start and (l - d * tick) * out < start)
    risk = (start - out * s) / 10000
    left, right = [
        (price * (d * 10000 - 19) - start) / (10000 * risk) for price in (a, b)
    ]
    full = (left + right) / 2
    for key, value in {
        "risk": risk,
        "first_r": left,
        "last_r": right,
        "full": full,
        "breakeven": 1 / (1 + full),
    }.items():
        same(r[key], value)
    width, days = periods(name, t)
    offset = p.end - t
    rows = []
    for a0, b0 in days:
        j = raw[:, 0].searchsorted(a0)
        day = raw[j : raw[:, 0].searchsorted(b0)]
        if len(day) != (b0 - a0) // 900 or not np.all(day[:, 5] > 0):
            continue
        require(np.array_equal(day[:, 0], np.arange(a0, b0, 900)))
        x = day[(day[:, 0] >= a0 + offset) & (day[:, 0] < min(b0, a0 + width) - 900)]
        if len(x) >= 4:
            rows.append((a0, b0, x))
    require(len(rows) == len(samples) == int(r["n"]))
    pay = []
    tails = []
    stops = second = 0
    for (u, v, x), q in zip(rows, samples, strict=True):
        require(
            (u, v, int(x[0, 0]), len(x))
            == tuple(int(q[k]) for k in ("start", "end", "offset", "length"))
            and v <= t < p.end
        )
        i, j, why, cash, extra = payoff(p, r, x)
        require((i, j, why) == (int(q["first"]), int(q["second"]), q["why"]))
        same(cash, q["net"])
        pay.append(cash)
        if i:
            same(extra, q["continuation"])
            tails.append(extra)
        else:
            require(not q["continuation"])
            stops += int(why in ("gap", "stop"))
        second += j
    n = len(pay)

    def avg(x):
        return fsum(x) / max(1, len(x))

    mu, trim, edge = avg(pay), avg(sorted(pay)[:-1]), avg(tails)
    if tails:
        same(edge, r["edge"])
    else:
        require(not r["edge"])
    same(r["mean"], mu)
    same(r["trimmed"], trim)
    gate = full >= 1 and n >= 15
    good = gate and mu > 1e-10
    weak = n >= 15 and len(tails) >= 5 and edge <= 0
    for f, y in {
        "first": len(tails),
        "second": second,
        "stops": stops,
        "room": gate,
        "path": good,
        "durable": good and trim > 1e-10,
        "weak": weak,
        "unsure": n >= 15 and (len(tails) < 5 or weak),
    }.items():
        require(int(r[f]) == int(y))


def verify(root, scores, paths):
    m = idx(loadcsv(paths / "plans.csv"), "key")
    raw = defaultdict(list)
    for r in loadcsv(paths / "paths.csv"):
        raw[r["key"]].append(r)
    stats = []
    for name, db, meta, plans in datasets(root, scores):
        file = (
            root / "early" / "sessions.npz"
            if name == "early"
            else root / "clocks" / ("extra.npz" if name == "extra" else "ny.npz")
        )
        with np.load(file) as x:
            tapes = {j: x[j] for j in {db.plans[k].symbol for k in plans}}
        count = 0
        for k in plans:
            p = db.plans[k]
            r = m.pop(k)
            t = int(db.table[k]["session"])
            require(
                int(r["session"]) == t
                and int(r["stamp"]) == p.end
                and name == r["source"]
            )
            samples = raw.pop(k, [])
            check_plan(p, r, tapes[p.symbol], meta[p.symbol], t, name, samples)
            count += len(samples)
        stats.append({"source": name, "plans": len(plans), "histories": count})
    require(not m and not raw)
    return stats


def work(root, paths, group, panel):
    db, folder, seq, s, m = load_data(root, paths, group, panel)
    out = defaultdict(list)
    tag = {"group": group, "panel": panel}
    with StudyTape(folder) as tape:
        book = ledger(root, db, tape, group)
        for p in seq:
            k = p.key
            hit = k in book.bank["halves"]
            detail = {
                "net": "",
                "hard": "",
                "first": "",
                "second": "",
                "final": "",
                "duration": "",
            }
            if hit:
                spec = tape.meta[p.symbol]
                qty = least_pair(p, spec)[0]
                scale = qty * float(spec["ctVal"]) * float(m[k]["risk"])
                q = book.quote("halves", k, qty, 14, 0)
                a = book.bank["halves"][k]
                detail.update(
                    net=q.net / scale,
                    hard=book.quote("halves", k, qty, 19, 5).net / scale,
                    first=int(bool(q.info["first"])),
                    second=q.info["second"],
                    final=a["reason"],
                    duration=a["exit_end"] - a["entry_time"],
                )
            out["opportunities"].append(
                dict(
                    **tag,
                    key=k,
                    symbol=p.symbol,
                    market=p.market,
                    stamp=p.end,
                    rank=s[k]["rank"],
                    trigger=int(hit),
                    **detail,
                )
            )
        if group != "aligned" or panel != "ny":
            return dict(out)
        for pool in ("primary", "recent"):
            t = limits(group, pool)[0]
            for arm in NEW:

                def simulate(part, t=t, arm=arm):
                    return choose(db, book, part, s, m, t, "main", arm, None)

                orig, logs = simulate(seq)
                stamps = sorted({r["stamp"] for r in logs})
                # Exhaust all selection timestamps, including ties.
                for last in stamps:
                    prefix, short = simulate([p for p in seq if p.end <= last])
                    require(short == [r for r in logs if r["stamp"] <= last])
                    for c, y in orig.items():
                        require(
                            prefix[c].bids
                            == {k: v for k, v in y.bids.items() if v[0] <= last}
                        )
                out["prefix"].append(
                    dict(**tag, pool=pool, arm=arm, stamps=len(stamps), plans=len(logs))
                )
                for kind, label, removed in omit(seq, orig[14, 0].tx):
                    replay, _history = simulate(
                        [p for p in seq if p.key not in removed]
                    )
                    for c, z in replay.items():
                        require(z.bids.keys().isdisjoint(removed))
                        out["deletion"].append(
                            dict(
                                **tag,
                                pool=pool,
                                arm=arm,
                                kind=kind,
                                label=label,
                                fee=c[0],
                                extra=c[1],
                                added=" ".join(sorted(z.tx.keys() - orig[c].tx.keys())),
                                **z.v,
                            )
                        )
    return dict(out)


def books(root, paths, study):
    m = idx(loadcsv(paths / "plans.csv"), "key")
    cache = {}
    with (
        StudyTape(root / "early") as early,
        StudyTape(root / "later") as late,
        StudyTape(root / "later" / "fresh") as fresh,
    ):

        def tapes(r):
            return (
                early
                if r["group"] == "history"
                else fresh
                if r["panel"] == "fresh"
                else late
            )

        rows = audit(study, tapes, {})
        for r in loadcsv(study / "locks.csv"):
            key = r["group"], r["panel"]
            if key not in cache:
                cache[key] = panel_data(root, *key)[0].plans
            validate_edit(r, tapes(r), cache[key])
    for r in loadcsv(study / "exits.csv"):
        require(float(r["qty"]) <= float(r["old_qty"]))
        if int(r["shifted"]):
            require(r["mode"] == "always" or int(m[r["key"]][r["mode"]]))
        if r["mode"] != "always" and not int(m[r["key"]][r["mode"]]) and int(r["end"]):
            require(r["end"] == r["old_end"] and r["why"] == r["old_why"])
            if r["qty"] == r["old_qty"]:
                same(r["net"], r["old"])
                same(r["back"], r["old_back"])
    return rows


def multiply(bids, factor):
    """Raise only original reservations. The exchange capacity stays unchanged."""
    if type(factor) is not int or factor not in (1, 2, 3, 5, 10):
        raise ValueError("unknown stress level")
    return {
        k: (t, float(D(str(amount)) * factor), float(D(str(q)) * factor))
        for k, (t, amount, q) in bids.items()
    }


def sensitivity(root, scores, paths):
    """Post hoc diagnostic; no parameter or outcome from this step goes into admission."""
    db, folder, seq, s, m = load_data(root, (scores, paths), "aligned", "ny")
    metrics = []
    tickets = []
    with StudyTape(folder) as tape:
        book = ledger(root, db, tape, "aligned")
        for pool in ("primary", "recent"):
            t = limits("aligned", pool)[0]
            base = baseline(db, book, seq, s, t)
            for arm in PRIMARY:
                ref, _ = choose(db, book, seq, s, m, t, "main", arm, base)
                part = [p for p in seq if p.key in ref[14, 0].bids]
                for factor in (1, 2, 3, 5, 10):
                    cap = {c: multiply(a.bids, factor) for c, a in ref.items()}
                    state = stream(
                        db,
                        book,
                        part,
                        t,
                        cap,
                        "reserve",
                        band=arm not in ("base", "veto_path", "veto_durable"),
                    )
                    check_state(db, book, state)
                    results = reconcile(db, book, part, t, state)
                    for c, r in results.items():
                        origin = ref[c]
                        require(
                            r.tx.keys() <= origin.tx.keys()
                            and r.bids.keys() <= origin.bids.keys()
                        )
                        require(
                            r.v["single"] <= 0.002500001
                            and r.v["total"] <= 0.012500001
                            and r.v["slots"] <= 5
                        )
                        if factor == 1:
                            require(r.bids == origin.bids)
                            for key in r.v:
                                same(r.v[key], origin.v[key])
                        fields = {
                            "pool": pool,
                            "arm": arm,
                            "factor": factor,
                            "fee": c[0],
                            "extra": c[1],
                        }
                        changed = 0
                        for k, x in sorted(origin.tx.items()):
                            y = r.tx.get(k, {})
                            spec = tape.meta[x["symbol"]]
                            amt = x["entry"] * float(spec["ctVal"]) * x["qty"]
                            want = cap[c][k][2]
                            q = y.get("qty", 0)
                            require(q <= want)
                            if q:
                                z = book.quote("halves", k, q, *c)
                                same(z.net, y["net"])
                            changed += int(q != x["qty"])
                            tickets.append(
                                dict(
                                    **fields,
                                    key=k,
                                    symbol=x["symbol"],
                                    qty=x["qty"],
                                    value=amt,
                                    requested=want,
                                    accepted=q,
                                    old=x["net"],
                                    net=y.get("net", 0),
                                    risk=stress(db.plans[k], spec, q),
                                    raw_risk=stress(db.plans[k], spec, want),
                                    linear=x["net"] * factor,
                                )
                            )
                        metrics.append(
                            dict(
                                **fields,
                                changed=changed,
                                raw=origin.v["net"] * factor,
                                **r.v,
                                **stats(r, origin),
                            )
                        )
    return metrics, tickets


def run(root, scores, paths, study, dest, expected=None):
    manifest()
    stats = verify(root, scores, paths)
    print(stats, flush=True)
    checks = books(root, paths, study)
    print(len(checks), "books", flush=True)
    model = refit(root, scores)
    print(len(model), "fits", flush=True)
    raised, tickets = sensitivity(root, scores, paths)
    parallel(root, (scores, paths), dest, work)
    export(dest / "checks.csv", stats)
    export(dest / "marks.csv", checks)
    export(dest / "fits.csv", model)
    export(dest / "requests.csv", raised)
    export(dest / "sizes.csv", tickets)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
