"""Observe exact risk limits at candidate timestamps without changing the order flow."""

from math import fsum

from account import amounts, choose
from analog_study import BOUNDS, account, select
from compare import loadcsv
from entry_queue import Arrivals
from queue_probe import arrivals
from verify_minute import require, same


class Snapshot:
    def __init__(self, seed, db, keys):
        self.seed = seed
        self.base = Arrivals(seed, db.plans, None)
        self.snap = {}
        self.keys = keys

    def __call__(self, now, block, held, cash, meta, limits, guards, pending):
        if now in self.keys:
            self.snap[now] = (list(block), list(held), cash, limits)
        return self.base(now, block, held, cash, meta, limits, guards, pending)


def trace(tape, db, root, out, n, rule, items):
    if not items:
        return []
    v = select(db, n, rule)
    rows = []
    q = root / (n + "_queue")
    r = "sizedLift" if rule == "union" else "sizedAdaptive"
    paths = loadcsv(q / (r + "_paired.csv"))
    require(len(paths) == 30 and not any(int(p["requests"]) for p in paths))
    stamps = {db.plans[x["old"]].end for x in items}
    for pair in paths:
        seed = int(pair["seed"])
        spy = Snapshot(seed, db, stamps)
        t, *_ = account(db, tape, v, 14, BOUNDS[n][0], handler=spy)
        same(fsum(r["net"] for r in t), pair["fifo_net"])
        for item in items:
            p, b = (db.plans[item[k]] for k in ("old", "new"))
            row = dict(
                seed=seed,
                old=p.key,
                new=b.key,
                end=p.end,
                cash=None,
                old_max=None,
                new_max=None,
                status="frozen",
            )
            rows.append(row)
            if p.end not in spy.snap:
                continue
            block, held, cash, limits = spy.snap[p.end]
            order = arrivals(block, seed)
            i, j = order.index(p), order.index(b)

            def size(a):
                return amounts(a, tape.meta[a.symbol], cash, notional=limits[a.key])

            x, y = size(p), size(b)
            row.update(cash=cash, old_max=x[0] if x else 0, new_max=y[0] if y else 0)
            if not x or not y:
                row["status"] = "under_min"
                continue
            if j < i:
                row["status"] = "new_first"
                continue

            def fifo(upto):
                return choose(
                    p.end,
                    order[:upto],
                    held,
                    cash,
                    tape.meta,
                    "fifo",
                    limits,
                    input_order=True,
                    side_limits=db.guards,
                )[0]

            old = next((slot for slot in fifo(j) if slot.key == p.key), None)
            if old is None:
                row["status"] = "old_absent"
            elif any(slot.key == b.key for slot in fifo(j + 1)):
                row["status"] = "direct"
            else:
                row["status"] = "other_constraints"
    return rows
