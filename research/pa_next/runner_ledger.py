"""Price the three-leg exit only after a legal order size has been assigned."""

from collections import defaultdict
from functools import lru_cache
from math import fsum
from types import SimpleNamespace

import numpy as np

from chain_cash import Journal, postings
from chain_check import validate
from clock_agree import CASES, minimum
from clock_profit import Settled, independent
from clock_stress import charge
from context_checks import realized
from cushion_panel import at
from pair_review import idx
from protect_study import cap_request
from recent_inputs import END
from runner_guard import PAIRED, quantity
from runner_paths import TARGET, extended
from verify_minute import require, same
from window_account import run
from window_verify import amounts


def schedule(a, b, qty, spec):
    first, next_size, last = quantity(qty, spec["lotSz"], spec["minSz"])
    split = bool(last and a["first"] and not a["trim"] and extended(a, b))
    if split:
        require(a["first"] < b["ready"] and b["exit_end"] >= a["exit_end"])
    sales = []
    if a["first"] or a["trim"]:
        sales.append(
            (
                a["first"] or a["trim"],
                first,
                a["half"] if a["first"] else a["trim_px"],
                "first" if a["first"] else "trim",
            )
        )
    if split:
        sales.append((a["exit_end"] - 60, next_size, a["final_px"], "second"))
        sales.append((b["exit_end"] - 60, last, b["final_px"], b["reason"]))
    else:
        sales.append(
            (a["exit_end"] - 60, first if sales else qty, a["final_px"], a["reason"])
        )
    require(all(a["entry_time"] <= t and q > 0 and px > 0 for t, q, px, _ in sales))
    require([x[0] for x in sales] == sorted(x[0] for x in sales))
    same(fsum(x[1] for x in sales), qty)
    return sales


class Valuation:
    def __init__(self, tape, bank):
        self.tape = tape
        self.bank = bank
        self.quote = lru_cache(maxsize=6000)(self._quote)

    def _quote(self, arm, k, qty, fee, extra):
        base, tail = PAIRED[arm]
        a, b = self.bank[base][k], self.bank[tail][k]
        info = self.tape.meta[a["symbol"]]
        face = float(info["ctVal"])
        sales = schedule(a, b, qty, info)
        three = len(sales) == 3
        finish = b if three else a
        residual = 2 * sales[-1][1] if three else 0.0
        parts = [(a, qty - residual)] + ([(b, residual)] if three else [])
        # Accounting decomposition only. Both shares are entered at the same fill.
        z, f = self.tape.prices("range", a["symbol"])
        events = defaultdict(list)
        for e, n in parts:
            for t, name, v in postings(dict(e, qty=n), z, f, face, fee):
                events[t, name].append(v)
            add = charge(e, n * face) if extra else 0.0
            if add:
                events[e["exit_end"], "stop_debit"].append(-add)
        cash = [(t, name, fsum(v)) for (t, name), v in sorted(events.items())]
        value = fsum(v for _, _, v in cash)
        price_r = fsum(n * realized(e, fee, bool(extra)) for e, n in parts) / qty
        same(value, price_r * qty * face * a["unit"])
        # Independent booking from actual lot-sized sales, including funding on
        # the quantity held BEFORE a sale at a funding timestamp.
        start, end = a["entry_time"], finish["exit_end"]
        m = at(z, start, end)
        require(np.array_equal(m[:, 0], np.arange(start, end, 60)))
        unit = qty * face
        entry = a["entry"]
        d = a["side"]
        delta = np.zeros(len(m))
        rem = np.zeros(len(m))
        delta[0] = -unit * entry * fee / 10000
        exit_cost = 0.0
        for stamp, q, px, why in sales:
            i = (stamp - start) // 60
            require(i < len(m) and m[i, 5] > 0)
            decrease = q * face
            rem[i] += decrease
            delta[i] += decrease * (d * (px - entry) - px * fee / 10000)
            if why in ("stop", "gap_stop", "crossed_guard"):
                extra_cost = extra * px * decrease / 10000
                delta[i] -= extra_cost
                exit_cost += extra_cost
        left = unit - rem.cumsum()
        same(left[-1], 0)
        left[-1] = 0
        carry = 0.0
        for t, rate in at(f, start + 1, end):
            i = int((t - start) / 60)
            require(i > 0 and t == m[i, 0])
            debit = d * left[i - 1] * m[i, 1] * rate
            carry += debit
            delta[i] -= debit
        compare = np.zeros(len(m))
        for t, _, v in cash:
            require(start < t <= end and t % 60 == 0)
            compare[(t - start) // 60 - 1] += v
        require(np.allclose(compare, delta, atol=1e-9, rtol=0))
        marks = delta.cumsum() + left * (d * (m[:, 4] - entry) - m[:, 4] * fee / 10000)
        same(marks[-1], value)
        peak = max(0.0, float(max(marks)))
        info = {
            "key": k,
            "market": a["market"],
            "symbol": a["symbol"],
            "side": d,
            "entry_time": start,
            "entry": entry,
            "exit_end": end,
            "net_r": price_r,
            "stress_r": price_r,
            "stop": finish["stop"],
            "reason": finish["reason"],
            "first": a["first"],
            "trim": a["trim"],
            "final_px": finish["final_px"],
            "second": int(a["reason"] in TARGET),
            "third": int(three and b["reason"] in TARGET),
            "extended": int(three),
            "runner": sales[-1][1] if three else 0.0,
            "peak": peak,
            "giveback": max(0.0, peak - max(0.0, value)),
            "slip": exit_cost,
            "carry": carry,
        }
        return SimpleNamespace(
            sales=sales,
            info=info,
            cash=cash,
            net=value,
            times=m[:, 0].astype(np.int64) + 60,
            delta=np.diff(marks, prepend=0.0),
        )


class Cash(Journal):
    def __init__(self, book, arm, fee, extra):
        super().__init__(book.tape, None, fee)
        self.book, self.arm, self.extra = book, arm, extra
        self.prices = {}

    def resolve(self, p, e, qty):
        require(p.key == e["key"] and p.key not in self.prices)
        q = self.prices[p.key] = self.book.quote(
            self.arm, p.key, qty, self.bp, self.extra
        )
        return q.info

    def register(self, trade):
        k = trade["key"]
        require(k not in self.seen and trade["entry_time"] >= self.clock)
        self.seen.add(k)
        q = self.prices[k]
        same(q.net, trade["net"])
        for t, name, v in q.cash:
            require(self.clock < t <= trade["exit_end"])
            self.pending[t].append({"key": k, "time": t, "kind": name, "change": v})


def account(db, book, seq, arm, fee, extra, start, mode, reference):
    journal = Cash(book, arm, fee, extra)
    budget = Settled(mode)
    caps = (
        db.caps
        if reference is None
        else {p.key: cap_request(p, db.caps[p.key], reference.get(p.key)) for p in seq}
    )
    trades, bids, history, counts = run(
        seq,
        book.tape.meta,
        caps,
        db.guards,
        db.pending,
        book.bank[PAIRED[arm][0]],
        shock=True,
        budget=budget,
        journal=journal,
        split_exit=journal.resolve,
    )
    money = validate(
        trades,
        bids,
        history,
        budget,
        journal.entries,
        db.plans,
        book.tape.meta,
        "floor",
    )
    require(
        counts["peak_slots"] <= 5
        and money["max_single"] <= 0.002500001
        and money["max_total"] <= 0.012500001
        and not counts.get("pending_across_batches", 0)
    )
    requests = {}
    used = defaultdict(float)
    for x in bids:
        k = x["key"]
        t = x["signal"]
        if reference is not None:
            stamp, value, n = reference[k]
            require(stamp == t and x["qty"] <= n and x["margin"] <= value)
        requests[k] = (t, x["margin"], x["qty"])
        risk = amounts(x, db.plans[k], book.tape.meta[db.plans[k].symbol])[-1]
        require(risk <= budget.caps[t][1] + 1e-8)
        used[t] += risk
    for r in budget.rows:
        require(
            used[r["time"]]
            <= max(0.0, r["cash"] - independent(r["peak"], mode) - r["risk"]) + 1e-8
        )
    tx = idx(trades, "key")
    require(
        set(tx) == journal.seen == journal.prices.keys() and len(bids) == len(requests)
    )
    prices = list(journal.prices.values())
    time, i = np.unique(
        np.concatenate([np.array([start, END]), *(x.times for x in prices)]),
        return_inverse=True,
    )
    nav = (
        500
        + np.bincount(
            i.ravel(), weights=np.concatenate([np.zeros(2), *(x.delta for x in prices)])
        ).cumsum()
    )
    net = fsum(x["net"] for x in trades)
    same(nav[-1], 500 + net)
    peak = np.maximum.accumulate(nav)
    result = {
        "n": len(tx),
        "orders": len(bids),
        "slots": counts["peak_slots"],
        "net": net,
        "dd": float(max(peak - nav)),
        "worst": min([0.0] + [x["net"] for x in trades]),
        "debit": fsum(min(0.0, x["net"]) for x in trades),
        "nav_back": float(max(nav) - nav[-1]),
        "giveback": fsum(x["giveback"] for x in trades),
        "flips": sum(x["peak"] > 1e-8 and x["net"] < 0 for x in trades),
        "first": sum(bool(x["first"]) for x in trades),
        "second": sum(x["second"] for x in trades),
        "third": sum(x["third"] for x in trades),
        "extended": sum(x["extended"] for x in trades),
        "breaches": sum(
            x["cash"] + 1e-8 < independent(x["peak"], mode) for x in budget.values
        ),
        "single": money["max_single"],
        "total": money["max_total"],
        "stock": sum(x["market"] == "stock" for x in trades),
    }
    return SimpleNamespace(
        bids=requests, tx=tx, t=time, nav=nav, prices=journal.prices, v=result
    )


def cycle(db, book, seq, arm, start, mode, limits=None):
    return {
        (fee, extra): account(
            db,
            book,
            seq,
            arm,
            fee,
            extra,
            start,
            mode,
            None if limits is None else limits[fee, extra],
        )
        for fee, extra in CASES
    }


def agree(db, book, seq, arm, start, mode, current):
    for _ in range(len(seq) + 2):
        request = minimum([x.bids for x in current.values()])
        if all(x.bids == request for x in current.values()):
            standard = current[14, 0].tx
            for (fee, extra), x in current.items():
                require(
                    x.tx.keys() == standard.keys()
                    and all(y["qty"] == standard[k]["qty"] for k, y in x.tx.items())
                )
                if extra:
                    same(
                        x.v["net"] + fsum(y["slip"] for y in x.tx.values()),
                        current[fee, 0].v["net"],
                    )
            return current
        current = cycle(db, book, seq, arm, start, mode, dict.fromkeys(CASES, request))
    raise ValueError("nonconvergent cost caps")
