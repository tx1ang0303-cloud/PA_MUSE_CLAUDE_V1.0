"""PA25. Offline factorial comparison of a loss reduction and early protection."""

import argparse
import json
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from allocation import money
from archive import HERE, utc
from balance_study import StudyTape
from compare import export, loadcsv
from legs_inputs import rates
from liquid_study import limit, measure
from payoff_study import prepare, ranking, summary
from regime_study import replay
from stage_verify import equity
from swing_study import weekly
from verify_minute import require, same
from window_account import run, shock_rate
from window_costs import check, concentration
from window_order import Touch, terminal
from window_study import dates

CASES = ("summer", "winter", "exact", "2024", "2025", "whole")
RULES = ("reserve", "cut", "flat", "both")
POOLS = ("pooled", "first", "second", "abc", "aligned")
HORIZONS = (5, 15, 60, 240, 1440, 4320)


@lru_cache(None)
def clock(case):
    if case in ("summer", "winter", "exact"):
        a, b = json.loads((HERE / "edge_calendars.json").read_text())[case]
        return ("summer" if case == "exact" else case), utc(a) // 1000, utc(b) // 1000
    w = dates(case)
    return "2026" if case == "whole" else case, w[0], w[-1]


def annotate(src, rows):
    with np.load(src / "frames.npz") as f:
        frames = dict(f)
    for r in rows:
        b = frames[r["period"] + "_" + r["symbol"]]
        stamp = int(r["end"])
        k = b[:, 0].searchsorted(stamp)
        require(b[k, 0] == stamp)
        o, h, l, c = map(money, b[k, 1:5])
        d = int(r["side"])
        r["aligned"] = d * (c - o) > 0 and d * (2 * c - h - l) >= 0


def matches(r, case, pool):
    require(pool in POOLS)
    y, a, b = clock(case)
    return (
        r["period"] == y
        and a <= int(r["end"]) < b
        and float(r["volume_cap"]) > 0
        and (
            pool == "pooled"
            or pool == r["family"]
            or (pool == "abc" and int(r["abc"]))
            or (pool == "aligned" and r["aligned"])
        )
    )


def flows(event):
    if event["trim"]:
        require(not event["first"] and event["trim_px"] > 0)
        return dict(event, first=event["trim"], half=event["trim_px"], trim=0)
    return event


def bank(rows, tape, out, rules=RULES):
    pending = {}
    events = {r: {} for r in rules}
    for r in rows:
        p = ranking(r, "floor")
        a, f = tape.prices(r["period"], p.symbol)
        cap = limit(a, p.end)
        same(cap, r["volume_cap"])
        if not cap:
            continue
        i, j = a[:, 0].searchsorted([p.end, p.expiry])
        z = a[i:j]
        require(np.array_equal(z[:, 0], np.arange(p.end, p.expiry, 60)))

        def hit(mask):
            v = np.flatnonzero((z[:, 5] > 0) & mask)
            return int(z[v[0], 0]) if len(v) else 0

        first = hit(z[:, 2] >= p.entry if p.side == 1 else z[:, 3] <= p.entry)
        adverse = hit(z[:, 3] <= p.stop if p.side == 1 else z[:, 2] >= p.stop)
        pending[p.key] = terminal(
            p, "prior", Touch(first, adverse), a, tape.meta[p.symbol], cap
        )
        if not first:
            continue
        for rule in rules:
            e = replay(
                p,
                r,
                tape.meta,
                {p.symbol} if r["cohort"] == "D" else set(),
                a,
                rates(f, p.end),
                rule="reserve",
                overlay="none" if rule == "reserve" else rule,
            )
            if e:
                require(e["entry_time"] == first and not e["missing"])
                events[rule][p.key] = e
    require(all(x.keys() == events["reserve"].keys() for x in events.values()))
    (out / "events.json").write_text(json.dumps(events, allow_nan=False))
    export(out / "pending.csv", [dict(key=k, **asdict(v)) for k, v in pending.items()])
    return pending, events


def probe(e, p, a, f):
    """Same accepted entry, just the initial stop or deadline. No account reuse."""
    t = e["entry_time"]
    i = a[:, 0].searchsorted(t)
    hard = p.exit_by or p.end + 72 * 3600
    k = a[:, 0].searchsorted(hard)
    while k < len(a) and a[k, 5] <= 0:
        k += 1
    require(
        k < len(a) and np.array_equal(a[i : k + 1, 0], np.arange(t, a[k, 0] + 60, 60))
    )
    d = p.side
    z = a[i : k + 1]
    stop = p.stop
    hit = np.flatnonzero((z[:, 5] > 0) & (d * (z[:, 3 if d == 1 else 2] - stop) <= 0))
    stop_at = i + int(hit[0]) if len(hit) else k + 1
    rows = []
    for horizon in HORIZONS:
        j = min(i + horizon, k)
        while a[j, 5] <= 0:
            j += 1
        px = a[j, 1]
        cut = stop_at < j
        if cut:
            j = stop_at
            px = stop if j == i else d * min(d * stop, d * a[j, 1])
        fees = f[(f[:, 0] > t) & (f[:, 0] <= a[j, 0])]
        carry = d * np.sum(a[a[:, 0].searchsorted(fees[:, 0]), 1] * fees[:, 1])
        q = e["risk"] / e["unit"]
        gross = d * (px - e["entry"]) * q
        cost = 0.0014 * (px + e["entry"]) * q
        rows.append(
            dict(
                key=p.key,
                market=p.market,
                horizon=horizon,
                exit_minute=int(a[j, 0]),
                price=px,
                stopped=int(cut),
                gross=gross,
                double_cost=cost,
                carry=carry * q,
                stress=gross - cost - carry * q,
            )
        )
    return rows


def fees(seq, meta, caps, guards, pending, ledger, bp):
    alt = {
        p.key: dict(e, net_r=e["net_r"] - (bp - 7) / 7 * e["cost_r"])
        for p in seq
        if (e := ledger.get(p.key))
    }
    t, d, h, c = run(seq, meta, caps, guards, pending, alt, shock=True)
    check(list(map(flows, t)), d, h, meta, bp)
    return concentration(t)


def compare(trades, base, ledger, a, b):
    delta = weekly(
        trades
        + [dict(signal=e["signal"], net=-e["net"], stress=-e["stress"]) for e in base],
        a,
        b,
    )
    effect = [e["risk"] * (ledger[e["key"]]["stress_r"] - e["stress_r"]) for e in base]
    up = math.fsum(x for x in effect if x > 1e-10)
    down = math.fsum(x for x in effect if x < -1e-10)
    diff = math.fsum(e["stress"] for e in trades) - math.fsum(e["stress"] for e in base)
    return dict(
        delta=diff,
        interval=delta["stress_interval"],
        better=sum(v > 1e-10 for v in effect),
        worse=sum(v < -1e-10 for v in effect),
        saved=up,
        sacrificed=down,
        quantity_and_selection=diff - up - down,
    )


def study(
    src,
    out,
    *,
    cases=CASES,
    pools=POOLS,
    rules=RULES,
    calendar=clock,
    select=matches,
    decorate=annotate,
):
    out.mkdir()
    rows = loadcsv(src / "plans.csv")
    decorate(src, rows)
    results = {}
    probes = []
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        pending, events = bank(rows, tape, out, rules)
        meta = tape.meta
        for case in cases:
            y, a, b = calendar(case)
            print(case, flush=True)
            for pool in pools:
                seq, caps, guards = prepare(
                    [r for r in rows if select(r, case, pool)], "floor"
                )
                plans = {p.key: p for p in seq}
                for rule in rules:
                    name = "_".join([case, pool, rule, "shock"])
                    ledger = events[rule]
                    t, d, h, c = run(
                        seq, meta, caps, guards, pending, ledger, shock=True
                    )
                    for e in t:
                        e["participation"] = (
                            e["qty"]
                            * float(meta[e["symbol"]]["ctVal"])
                            * e["entry"]
                            / e["turnover"]
                        )
                    check(list(map(flows, t)), d, h, meta, 7)
                    if rule == "reserve":
                        base = t
                        if pool in ("pooled", "first", "second"):
                            for e in t:
                                for z in probe(
                                    e, plans[e["key"]], *tape.prices(y, e["symbol"])
                                ):
                                    probes.append(dict(case=case, pool=pool, **z))
                    export(out / (name + ".csv"), t)
                    export(out / (name + "_decisions.csv"), d)
                    export(out / (name + "_occupancy.csv"), h)
                    trades = list(map(flows, t))
                    curve, days = equity(
                        int(y)
                        if y.isdigit()
                        else 2026
                        if y == "recent"
                        else 2024
                        if y in ("spring", "july")
                        else 2023,
                        trades,
                        meta,
                        lambda _, s: tape.prices(y, s),
                        name,
                    )
                    export(
                        out / (name + "_daily.csv"),
                        [r for r in days if r["day"] + 86400 > a],
                    )
                    legs = measure(trades, lambda s: tape.prices(y, s)[0], meta)
                    trimmed = {r["key"] for r in t if r["trim"]}
                    for leg in legs:
                        if leg["key"] in trimmed and leg["leg"] == "first":
                            leg["leg"] = "loss_cut"
                    export(out / (name + "_legs.csv"), legs)
                    parts = {}
                    for key in ["total", "crypto"] + (
                        ["stock"] if case in ("whole", "recent") else []
                    ):
                        data = [e for e in t if key in ("total", e["market"])]
                        v = summary(data, a, b)
                        v.update(
                            trim=sum(e["trim"] > 0 for e in data),
                            protected=sum(e["protected"] > 0 for e in data),
                            after_cut_target=sum(
                                e["trim"] > 0 and e["milestone"] > 0 for e in data
                            ),
                            worst=min((e["stress"] for e in data), default=0.0),
                        )
                        for k in ("gross", "cost", "carry"):
                            v[k] = math.fsum(e[k + "_r"] * e["risk"] for e in data)
                        parts[key] = v
                    gaps = {}
                    for gap in (0.01, 0.02):
                        rates0 = [
                            shock_rate(plans[e["key"]], gap)
                            * e["margin"]
                            / e["capital"]
                            for e in d
                        ]
                        gaps[str(gap)] = dict(
                            maximum=max(rates0, default=0.0),
                            above=sum(x > 0.0025 + 1e-10 for x in rates0),
                        )
                    require(gaps["0.01"]["above"] == 0)
                    results[name] = dict(
                        account=c,
                        intraday=curve,
                        sections=parts,
                        gaps=gaps,
                        above_tenth=sum(e["share"] > 0.1 for e in legs),
                        above_full=sum(e["share"] > 1 for e in legs),
                        waiting_minutes=sum(
                            (w["release"] - r["signal"]) // 60
                            for w, r in zip(h, d, strict=True)
                        ),
                        paired=compare(t, base, ledger, a, b),
                        fees={
                            str(bp): fees(seq, meta, caps, guards, pending, ledger, bp)
                            for bp in (14, 19)
                        },
                    )
    export(out / "horizons.csv", probes)
    (out / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("inputs", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    study(a.inputs, a.out)
