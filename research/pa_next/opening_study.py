"""Paired and autonomous openings in the existing staged paper account."""

import sys
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from types import SimpleNamespace

from analog_study import account
from archive import utc
from attempt_run import inventory
from balance_study import StudyTape
from chain_check import verify_positions
from chain_study import iso
from compare import export
from mid_study import restricted
from opening_paths import prepare, read
from opening_range import START, STUDIES, accept
from protect_study import group
from recent_inputs import END, SHIFT
from recent_replay import interval
from signal_study import impact
from verify_minute import require, same

POOLS = ("primary", "reserve", "recent")
TESTS = (*STUDIES, "width_free", "continuation_free", "cost", "cost_free")
MONTHS = [
    utc(f"{y}-{m:02d}-01") // 1000
    for y in range(2024, 2027)
    for m in range(1, 13)
    if START <= utc(f"{y}-{m:02d}-01") // 1000 <= END
]


def economic(p):
    from decimal import Decimal as D

    from allocation import split_rooms

    a, b = split_rooms(p, fee_bps=19)
    x = D(str(p.entry))
    stop = D(str(p.stop)) - p.side * x * D(".001")
    risk = p.side * (x - stop) + D(".0014") * (x + stop)
    return a >= 1 and b >= 2 and D(".014") * (x + D(str(p.partial))) <= risk


def subset(db, pool, label):
    if pool not in POOLS or label not in TESTS:
        raise ValueError("unknown case")
    return [
        p
        for k, p in db.plans.items()
        if (int(db.table[k]["rank"]) > 12) == (pool == "reserve")
        and (pool != "recent" or p.end >= SHIFT)
        and (
            economic(p)
            if label in ("cost", "cost_free")
            else accept(db.table[k], label.removesuffix("_free"))
        )
    ]


def horizons(idx, start, db, fills, v, tape):
    i = MONTHS.index(start)
    if i == len(MONTHS) - 1:
        return []
    end = MONTHS[min(i + 3, len(MONTHS) - 1)]
    z = [x for x in fills if x["entry_time"] < end]
    t, nav, *_ = verify_positions(
        z, v.entries, tape, db.series, 14, [], bounds=(start, END)
    )
    periods = []
    for length in (1, 3):
        if i + length >= len(MONTHS):
            continue
        finish = MONTHS[i + length]
        rows = [x for x in z if x["entry_time"] < finish]
        opened = sum(x["exit_end"] > finish for x in rows)
        path = nav[t <= finish]
        net = float(path[-1] - 500)
        if not opened:
            same(net, fsum(x["net"] for x in rows))
        periods.append(
            dict(
                **idx,
                start=iso(start),
                end=iso(finish),
                months=length,
                n=len(rows),
                stock=sum(x["market"] == "stock" for x in rows),
                open_count=opened,
                net=net,
                pct=net / 5,
            )
        )
    return periods


class Accounts:
    def __init__(self, idx, book, first):
        self.idx = idx
        self.book = book
        self.first = first
        self.extra = []
        self.windows = []
        self.orders = []
        self.diagnostics = []

    def __call__(self, db, tape, v, fee, start):
        key = self.idx["variant"]
        seq = [p for p in v.seq if p.end >= start]
        parallel = key != "union" and not key.endswith("_free")
        base_caps = [self.book[start][0]] if parallel else []
        base_db = restricted(db, seq, base_caps)
        standard = SimpleNamespace(**vars(v))
        standard.entries = {
            p.key: db.events["base"][p.key] for p in seq if p.key in db.events["base"]
        }
        _, first, *_ = account(base_db, tape, standard, fee, start)

        def caps(orders):
            return {x["key"]: (x["signal"], x["margin"], x["qty"]) for x in orders}

        def covered(orders, prior):
            for k, (ts, amount, q) in orders.items():
                t0, m0, q0 = prior[k]
                require(ts == t0 and amount <= m0 and q <= q0)

        ceiling = caps(first)
        if parallel:
            covered(ceiling, self.book[start][0])
        layers = [ceiling]
        if parallel:
            layers.append(self.book[start][1])
        alt = restricted(db, seq, layers)
        event_state = {}

        def trace(now, block, held, capital, limits):
            if start == self.first and fee == 14:
                for plan in block:
                    event_state[plan.key] = (capital, len(held), limits[plan.key])

        result = account(alt, tape, v, fee, start, observe=trace)
        fills, orders, history, _counts, _money, _cash = result
        placed = caps(orders)
        for layer in layers:
            covered(placed, layer)
        realized = {x["key"]: x["net"] for x in fills}
        require(len(realized) == len(fills) and len(placed) == len(orders))
        if key == "union":
            self.book[start] = (ceiling, placed, realized)
        original = self.book[start][2]
        if parallel:
            require(realized.keys() <= original.keys())
        allowed = {p.key for p in seq}
        retained = fsum(value for k, value in original.items() if k in allowed)
        self.extra.append(
            {
                "worse": impact(original, realized),
                "delta": fsum(realized.values()) - fsum(original.values()),
                "fixed": retained,
                "retained": sum(k in allowed for k in original),
                "new": sum(k not in original for k in realized),
                "stock": sum(y["market"] == "stock" for y in fills),
            }
        )
        if start == self.first:
            self.orders.extend(
                dict(**self.idx, key=k, signal=t, amount=m, qty=q)
                for k, (t, m, q) in placed.items()
            )
            if fee == 14:
                status = {h["key"]: h["result"] for h in history}
                for p in seq:
                    k = p.key
                    cash_at, occ, lim = event_state.get(k, (None, None, None))
                    reason = status.get(
                        k,
                        "frozen"
                        if k not in event_state
                        else "no_baseline"
                        if not alt.caps[k]
                        else "budget_or_size",
                    )
                    self.diagnostics.append(
                        dict(
                            **self.idx,
                            key=k,
                            symbol=p.symbol,
                            market=p.market,
                            family=db.table[k]["family"],
                            time=p.end,
                            cap=lim,
                            cash=cash_at,
                            slots=occ,
                            hit=int(k in v.entries),
                            reserved=int(k in placed),
                            filled=int(k in realized),
                            net=realized.get(k),
                            reason=reason,
                        )
                    )
        if self.idx["sample"] != "recent" and fee == 14:
            self.windows.extend(horizons(self.idx, start, db, fills, v, tape))
        return result


def simulate(
    src,
    results,
    sample,
    fee,
    *,
    variants=TESTS,
    choose=subset,
    origins=MONTHS,
    exit_book=None,
):
    require(variants[0] == "union" and len(variants) == len(set(variants)))
    require(origins and origins == MONTHS[-len(origins) :])
    dest = results / (sample + "_" + str(fee))
    dest.mkdir()
    db = read(results)
    starts = [SHIFT] if sample == "recent" else origins
    bounds = (starts[0], END)
    book = {}
    tables = {
        name: []
        for name in (
            "accounts",
            "trades",
            "starts",
            "orders",
            "plans",
            "periods",
            "weeks",
        )
    }
    with StudyTape(src) as tape:
        for label in variants:
            seq = choose(db, sample, label)
            events = exit_book[label] if exit_book is not None else db.events["runner"]
            require(events.keys() == db.events["runner"].keys())
            v = SimpleNamespace(
                seq=seq,
                pending=db.pending,
                rank=None,
                entries={p.key: events[p.key] for p in seq if p.key in events},
            )
            idx = {
                "sample": sample,
                "variant": label,
                "trial": "runner_cap"
                if exit_book is None or label == "union"
                else label,
                "fee": fee,
            }
            batch = Accounts(idx, book, starts[0])
            row, w, ts, states, _, _ = group(
                tape, db, v, fee, bounds, starts, "base", {}, run_account=batch
            )
            if label == "union":
                ref = w
            comparison = interval(w - ref)
            lead = batch.extra[0]
            same(lead["stock"], row["stock"])
            tables["accounts"].append(
                dict(
                    **idx,
                    **row,
                    signals=len(seq),
                    stock_plans=sum(p.market == "stock" for p in seq),
                    triggers=len(v.entries),
                    paired_lower=comparison["lower"],
                    paired_upper=comparison["upper"],
                    **{k: x for k, x in lead.items() if k != "stock"},
                )
            )
            tables["trades"].extend(dict(**idx, **x) for x in ts)
            for x, a in zip(states, batch.extra, strict=True):
                x.pop("expanded")
                tables["starts"].append(dict(**idx, **x, **a))
            tables["orders"].extend(batch.orders)
            tables["plans"].extend(batch.diagnostics)
            tables["periods"].extend(batch.windows)
            tables["weeks"].extend(dict(**idx, i=i, net=net) for i, net in enumerate(w))
            print(sample, fee, label, "verified", flush=True)
    for name, rows in tables.items():
        if rows:
            export(dest / (name + ".csv"), rows)


def study(src, dest):
    import hashlib

    path = Path(__file__).with_name("range46_addendum.json")
    require(
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "046098fd79e6222babf21052bee3f48639a4b166d5a05bdbcff327da32581ccd"
    )
    dest.mkdir()
    prepare(src, dest)
    run_pools(src, dest)


def run_pools(src, dest):
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs = [
            pool.submit(simulate, src, dest, n, bp) for bp in (14, 7, 19) for n in POOLS
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("opening_study.py SOURCE NEW_DEST [EXPECTED]")
    study(*map(Path, sys.argv[1:3]))
    if len(sys.argv) == 4:
        require(inventory(Path(sys.argv[2])) == inventory(Path(sys.argv[3])))
        print("Identical replay")
