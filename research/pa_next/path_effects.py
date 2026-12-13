"""Fixed-intent and account diagnostics. Outcomes here never enter a trading decision."""

from math import fsum

import numpy as np

from analog import NAMES
from chain_cash import postings
from compare import export, loadcsv
from path_study import MODES, POOLS
from verify_minute import require, same

HORIZONS = (15, 60, 240, 1440, 4320)
PAIRS = [("plain", m) for m in MODES[1:]] + [
    ("confirm5", "confirm0"),
    ("confirm5", "return"),
    ("return", "early"),
]
COST = 0.0014


def horizon(p, e, a):
    t = e["entry_time"]
    last = min(p.end + 259200, p.exit_by or p.end + 259200)
    i = int(a[:, 0].searchsorted(t))
    j = int(a[:, 0].searchsorted(last))
    while j < len(a) and a[j, 5] <= 0:
        j += 1
    require(j < len(a) and i < j and a[i, 0] == t and a[i, 5] > 0)
    w = a[i : j + 1]
    require(
        (np.diff(w[:, 0]) == 60).all()
        and np.isfinite(w).all()
        and (w[:, 1:5] > 0).all()
        and (w[:, 5] >= 0).all()
    )
    return w[w[:, 5] > 0], last


def settle(e, a, f, t, px, first=0):
    trade = dict(e, first=first, trim=0, qty=1, exit_end=int(t) + 60, final_px=px)
    return fsum(x for _, _, x in postings(trade, a, f, 1, 14)) / e["unit"]


def marks(p, e, w, last, a, f):
    i = e["entry_time"]
    for h in HORIZONS:
        want = i + h * 60
        decision = min(want, last)
        t, px = w[w[:, 0].searchsorted(decision), :2]
        gross = p.side * (px - e["entry"]) / e["unit"]
        cost = COST * (e["entry"] + px) / e["unit"]
        funding = (
            -p.side
            * fsum(a[a[:, 0].searchsorted(u), 1] * r for u, r in f if i < u <= t)
            / e["unit"]
        )
        net = gross + funding - cost
        same(net, settle(e, a, f, t, px))
        yield dict(
            minutes=h,
            capped=int(want > last),
            lag=int(t - decision),
            at=int(t),
            price=px,
            from_trigger=p.side * (px - p.entry) / e["unit"],
            gross=gross,
            cost=cost,
            funding=funding,
            net=net,
        )


def barriers(p, e, w, last, a, f, split):
    """Original structural stop only. Optionally take 50% at TP1 and the rest at TP2."""
    d = p.side
    first = 0

    def result(px, reason):
        return dict(
            at=int(t),
            px=px,
            first=first,
            reason=reason,
            net=settle(e, a, f, t, px, first),
        )

    for t, o, h, l, c, v in w:
        opening = t == e["entry_time"]
        if not opening and d * (o - p.stop) <= 0:
            return result(o, "gap")
        if t >= last:
            return result(o, "time")
        if split:
            if d * (o - p.target) >= 0:
                return result(o if opening else p.target, "target")
            if not first and d * (o - p.partial) >= 0:
                require(not opening)
                first = int(t)
        good, bad = (h, l) if d > 0 else (l, h)
        if d * (bad - p.stop) <= 0:
            return result(p.stop, "stop")
        if split:
            if not first and d * (good - p.partial) >= 0:
                first = int(t)
            if d * (good - p.target) >= 0:
                return result(p.target, "target")
    raise ValueError("unfinished path")


def directions(db, tape, out):
    rows, tests = [], []
    for k, e in db.events["plain"].items():
        p = db.plans[k]
        r = db.table[k]
        a, f = tape.prices(db.series[k], p.symbol)
        w, last = horizon(p, e, a)
        meta = dict(
            key=k, sample=r["sample"], source=r["source"], market=p.market, side=p.side
        )
        rows.extend(dict(**meta, **x) for x in marks(p, e, w, last, a, f))
        hard = barriers(p, e, w, last, a, f, False)
        split = barriers(p, e, w, last, a, f, True)
        actual = e["stress_r"]
        same(
            fsum(x for _, _, x in postings(dict(e, qty=1), a, f, 1, 14)) / e["unit"],
            actual,
        )
        hit = split["first"] or (split["at"] if split["reason"] == "target" else 0)
        tests.append(
            dict(
                **meta,
                entry=e["entry_time"],
                deadline=last,
                until=int(w[-1, 0]),
                exit_end=e["exit_end"],
                actual=actual,
                later=int(hit >= e["exit_end"]),
                protected=max(0, actual - split["net"]),
                foregone=max(0, split["net"] - actual),
                **{"hard_" + n: v for n, v in hard.items()},
                **{"split_" + n: v for n, v in split.items()},
            )
        )
    export(out / "direction.csv", rows)
    export(out / "barriers.csv", tests)


def effects(a, b, old, new):
    """Hold old lots and exit cash prices fixed for the entry term; no cross-symbol pairing."""
    for k in sorted(old.keys() | new.keys()):
        x, y = old.get(k), new.get(k)
        before, after, price, path, size, skip_win, skip_loss, extra = [0.0] * 8
        delay = ""
        if x:
            before = float(x["net"])
            q = float(x["risk"])
            same(before, q * a[k]["stress_r"])
        if y:
            after = float(y["net"])
            same(after, float(y["risk"]) * b[k]["stress_r"])
        if x and y:
            u, v = a[k], b[k]
            require(u["side"] == v["side"] and u["unit"] == v["unit"])
            delay = v["entry_time"] - u["entry_time"]
            price = q * (u["side"] + COST) * (u["entry"] - v["entry"]) / u["unit"]
            path = q * v["stress_r"] - before - price
            size = after - q * v["stress_r"]
            kind = "common"
        elif x:
            skip_win = -max(0, before)
            skip_loss = -min(0, before)
            kind = "removed"
        else:
            extra = after
            kind = "added"
        same(after - before, fsum((price, path, size, skip_win, skip_loss, extra)))
        yield dict(
            key=k,
            status=kind,
            delay=delay,
            before=before,
            after=after,
            price=price,
            path=path,
            size=size,
            skip_win=skip_win,
            skip_loss=skip_loss,
            extra=extra,
            change=after - before,
        )


def compare(db, root, out):
    rows, totals = [], []
    for sample in (*NAMES, "new"):
        for scope in ("intent", *POOLS):
            if scope != "intent" and sample == "new":
                continue

            def batch(m):
                if scope == "intent":
                    return {
                        k: dict(risk=1, net=e["stress_r"])
                        for k, e in db.events[m].items()
                        if db.table[k]["sample"] == sample
                    }
                return {
                    r["key"]: r
                    for r in loadcsv(root / sample / f"{scope}-{m}_14_trades.csv")
                }

            batches = {m: batch(m) for m in MODES}
            for x, y in PAIRS:
                meta = dict(sample=sample, scope=scope, old=x, new=y)
                group = list(
                    effects(db.events[x], db.events[y], batches[x], batches[y])
                )
                rows.extend(dict(**meta, **r) for r in group)
                totals.append(
                    dict(
                        **meta,
                        common=sum(r["status"] == "common" for r in group),
                        delayed=sum(r["delay"] not in ("", 0) for r in group),
                        missed=sum(r["status"] == "removed" for r in group),
                        added=sum(r["status"] == "added" for r in group),
                        **{
                            k: fsum(r[k] for r in group)
                            for k in (
                                "before",
                                "after",
                                "price",
                                "path",
                                "size",
                                "skip_win",
                                "skip_loss",
                                "extra",
                                "change",
                            )
                        },
                    )
                )
    export(out / "changes.csv", rows)
    export(out / "totals.csv", totals)
