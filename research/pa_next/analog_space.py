"""Necessary conditions before lot rounding, queue occupancy or cancel latency."""

from collections import Counter, defaultdict
from itertools import permutations

from allocation import quality
from chain_queue import prices, shock
from compare import export, loadcsv
from minute import unit
from verify_minute import require


def isolate(tape, db, v, pairs):
    """One hypothetical contested slot. No portfolio allocation or fill credit."""
    from dataclasses import replace

    from account import amounts
    from allocation import Request, Slot, Snapshot, version
    from analog import reduced_limit
    from bounded_queue import BoundedQueue
    from edge_budget import shock_rate, swap_limit
    from follow import ProbeDelay

    delay = ProbeDelay([], None)
    delay.windows.update(db.windows)
    rows = []
    for (old, new), r in pairs.items():
        if not r["possible"]:
            continue
        a, b = db.plans[old], db.plans[new]

        def limit(p):
            return min(
                db.caps[p.key], 1.25 / shock_rate(p, 0.01), 1.25 / shock_rate(p, 0.02)
            )

        row = dict(
            old=old,
            new=new,
            old_qty=0,
            new_qty=0,
            uncapped=0,
            adjusted=0,
            confirmed=0,
            hit=0,
            old_net=None,
            new_net=None,
            result="old_min",
        )
        rows.append(row)
        x = amounts(a, tape.meta[a.symbol], 500, notional=limit(a))
        if not x:
            continue
        row["old_qty"] = x[0]
        incumbent = Slot(
            a.key,
            a.symbol,
            "system",
            "working",
            x[1],
            x[2],
            True,
            exchange_id="paper/" + old,
            request=Request(a, x[1], x[2], True, a.end, True),
            version=version(a),
        )
        snap = Snapshot(
            "offline", 1, a.end, 6.25, 450, (incumbent,), True, False, True, 5
        )
        compare = BoundedQueue(
            snap,
            dual=True,
            shock=True,
            forecasts={p: v.grades[p] for p in (a, b)},
            projected_cap=True,
        )
        require(not compare.frozen)
        cap = min(limit(b), swap_limit(b, incumbent))

        def candidate(adjust):
            budget = (
                replace(incumbent, risk=reduced_limit(v.grades, b, incumbent))
                if adjust
                else incumbent
            )
            y = amounts(b, tape.meta[b.symbol], 500, budget, notional=cap)
            if not y:
                return None
            req = Request(b, y[1], y[2], True, b.end, True)
            if not compare.better(req, incumbent):
                return None
            return req

        req = candidate(True)
        row.update(uncapped=int(bool(candidate(False))), adjusted=int(bool(req)))
        if not req:
            row["result"] = "rounded"
            continue
        at = a.end + 60
        if delay.crossed(a, at):
            row["result"] = "uncertain"
            continue
        fresh = delay.cap(b, at, cap)
        y = amounts(b, tape.meta[b.symbol], 500, req, notional=fresh)
        if not y or not compare.better(
            replace(req, risk=y[1], margin=y[2], checked_at=at), incumbent
        ):
            row["result"] = "missed"
            continue
        require(r["net_low"] < y[1] / x[1] <= r["loss_high"] + 1e-10)
        entry = v.entries.get(new)
        require(not entry or entry["entry_time"] >= at)
        row.update(
            new_qty=y[0],
            confirmed=1,
            hit=int(bool(entry)),
            old_net=db.results[v.modes[old]][old].net * x[1],
            new_net=db.results[v.modes[new]][new].net * y[1],
            result="fill" if entry else "unfilled",
        )
    return rows


def interval(a, b, o, g):
    """Bound x = requested risk / original risk. Lower bound strict. Ignore minimum lots and cash caps."""
    ma, mb = (p.entry * 1.001 / unit(p) for p in (a, b))
    ceiling = min(
        1.0, ma / mb, *(shock(a, ma, x) / shock(b, mb, x) for x in (0.01, 0.02))
    )
    before = [y for bp in (7, 14, 19) for y in prices(a, 1, bp)]
    after = [y for bp in (7, 14, 19) for y in prices(b, 1, bp)]
    require(min(before + after) > 0)
    floor = max(x / y for x, y in zip(before, after, strict=True))
    stats = dict(
        low=floor,
        high=ceiling,
        dual=int(floor < ceiling),
        known=int(o is not None and g is not None),
        more=0,
        positive=0,
        net_low=None,
        loss_high=None,
        possible=0,
    )
    if o is None or g is None:
        return stats
    stats.update(more=int(g.filled > o.filled), positive=int(g.robust > 0))
    if g.robust <= 0:
        return stats
    require(g.stress > 0 and g.net > 0)
    low = max(floor, o.net / g.net, o.stress / g.stress)
    high = min(
        [ceiling] + [x / y for x, y in ((o.debit, g.debit), (o.bad, g.bad)) if y < 0]
    )
    stats.update(
        net_low=low, loss_high=high, possible=int(g.filled > o.filled and low < high)
    )
    return stats


def space(folder, n, label, plans, grades):
    buckets = defaultdict(list)
    for p in plans:
        buckets[p.end, p.market].append(p)
    pairs = {}
    for group in buckets.values():
        for p, q in permutations(group, 2):
            if quality(q) <= quality(p):
                continue
            key = p.key, q.key
            pairs[key] = dict(
                old=p.key,
                new=q.key,
                time=p.end,
                market=p.market,
                old_score=quality(p),
                new_score=quality(q),
                **interval(p, q, grades.get(p), grades.get(q)),
            )
    counts = Counter()
    stages = ("dual", "known", "more", "positive", "possible")
    for v in pairs.values():
        for k in stages:
            if not v[k]:
                break
            counts[k] += 1
    export(folder / f"{n}_{label}_space.csv", list(pairs.values()))
    return dict(total=len(pairs), **{k: counts[k] for k in stages}), pairs


def requests(folder, n, label, v, pairs):
    q = folder / (n + "_queue")
    planned = {p.key: p for p in v.seq}
    details = []
    for r in loadcsv(q / (label + "_requests.csv")):
        old, new = r["old"], r["new"]
        p, b = planned[old], planned[new]
        o, g = v.grades.get(p), v.grades.get(b)
        comparison = pairs.get((old, new))
        if comparison is not None:
            ratio = float(r["request_risk"]) / float(r["old_risk"])
            require(comparison["low"] < ratio <= comparison["high"] + 1e-10)
        reason = "incomplete"
        if p.market != b.market:
            reason = "market"
        elif o and g:

            def advantage(risk, field):
                return getattr(g, field) * risk - getattr(o, field) * float(
                    r["old_risk"]
                )

            def net(risk):
                return min(advantage(risk, k) for k in ("net", "stress")) > 1e-8

            def loss(risk):
                return min(advantage(risk, k) for k in ("debit", "bad")) >= 0

            size = float(r["request_risk"])
            reason = next(
                (
                    k
                    for k, ok in [
                        ("fill", g.filled > o.filled),
                        ("robust", g.robust > 0),
                        ("value", net(size)),
                        ("debit", loss(size)),
                    ]
                    if not ok
                ),
                "pass",
            )
            if label != "union" and r["outcome"] == "confirmed":
                require(net(float(r["risk"])) and loss(float(r["risk"])))
        if label != "union":
            require(reason == "pass" and comparison["possible"])
        details.append(
            dict(
                **r,
                old_hits=o.filled if o else None,
                new_hits=g.filled if g else None,
                old_stress=o.robust if o else None,
                new_stress=g.robust if g else None,
                diagnosis=reason,
            )
        )
    return details
