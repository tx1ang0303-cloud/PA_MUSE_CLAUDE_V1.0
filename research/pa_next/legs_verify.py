"""Rebuild the scan, count each pattern on its prefix, and value paths independently."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from allocation import money
from balance_study import StudyTape
from breadth import Context
from compare import loadcsv
from floor_probe import readplan
from legs_inputs import paths
from legs_queue import check_amounts
from legs_study import CASES, RULES, members, select
from liquid_study import limit
from payoff_study import prepare
from retention_verify import check_arrivals, check_reserves, verify_clock
from second_entry import scan
from stage_verify import path
from verify_minute import audit, require, same


def pattern(data, r, tick):
    p = readplan(r)
    stamp = data[:, 0]
    k, j = stamp.searchsorted([p.extreme_end, p.end])
    a = data[k - 19 : j + 1]
    d = p.side
    t, o, h, l, c, v, seq, session = a.T
    up = d * (h if d == 1 else l)
    dn = d * (l if d == 1 else h)
    require(
        21 <= len(a) <= 28
        and t[0] == p.wave_start
        and t[-1] == p.end == p.known_at == p.decision_time
    )
    require(
        (np.diff(seq) == 1).all()
        and (v > 0).all()
        and (session[19:] == session[-1]).all()
    )
    require(max(up[:19]) < d * c[19] and min(dn[:10]) < min(dn[10:20]))
    require(max(up[20:]) < up[19] and min(dn[20:]) > min(dn[:20]))
    rises = np.flatnonzero(np.diff(up[19:]) > 0) + 20
    falls = np.flatnonzero((np.diff(up[19:]) < 0) & (np.diff(dn[19:]) < 0)) + 20
    require(falls[-1] == len(a) - 1 and p.expiry == p.end + 900)
    if p.setup[1] == "1":
        require(len(rises) == 0 and len(falls) == 1 and int(r["abc"]) == 0)
    else:
        i = int(rises[0])
        require(
            falls[0] < i and len(falls[falls > i]) == 1 and t[i] == int(r["attempt"])
        )
        require(all(dn[x] >= dn[x - 1] for x in rises))
        require(all(up[x] >= up[x - 1] for x in range(i, rises[-1] + 1)))
        bottom = min(range(20, i), key=dn.__getitem__)
        turn = max(range(i, len(a) - 1), key=up.__getitem__)
        require(t[bottom] == int(r["leg_a"]) and t[turn] == int(r["leg_b"]))
        peak = money(up[19])
        q = money(min(dn[turn + 1 :]))
        flag = (
            min(q, money(dn[bottom])) * 2 >= peak + money(min(dn[:20]))
            and 3 * (money(up[turn]) - q) >= peak - money(dn[bottom])
            and 2 * money(d * c[-1]) >= money(up[-1]) + money(dn[-1])
            and any(d * (c[z] - o[z]) >= 0 for z in (-3, -2, -1))
        )
        require(int(flag) == int(r["abc"]))
    step = money(tick)

    def floor(x):
        return int((x / step).to_integral_value(rounding="ROUND_FLOOR"))

    require(money(p.entry) * d == step * (1 - floor(-money(up[-1]))))
    require(money(p.stop) * d == step * (floor(money(min(dn[20:]))) - 1))
    require(money(r["partial"]) * d == step * floor(money(up[19])))
    require(
        money(p.target) * d == step * floor(2 * money(up[19]) - money(min(dn[20:])))
    )


def signals(src, tape, table, stats):
    ctx = {}
    for r in loadcsv(src / "breadth.csv"):
        b = Context(
            **{k: v if k == "market" else int(v) for k, v in r.items() if k != "state"}
        )
        ctx[b.stamp, b.market] = b.state()
        require(r["state"] == ("" if b.state() is None else str(b.state())))
    seen = set()
    with np.load(src / "frames.npz") as frames:
        for cat in loadcsv(src / "catalog.csv"):
            y, s, m = cat["period"], cat["symbol"], cat["market"]
            b = frames[y + "_" + s]
            stats["histories"] += 1
            for q in scan(b, s, m, tape.meta[s], int(y) if y.isdigit() else y):
                key = q["key"]
                require(key not in seen)
                seen.add(key)
                r = table[key]
                require(all(r[k] == v for k, v in cat.items()))
                require(
                    all(r[k] == ("" if v is None else str(v)) for k, v in q.items())
                )
                state = ctx.get((q["end"], m))
                require(r["state"] == ("" if state is None else str(state)))
                pattern(b, r, tape.meta[s]["tickSz"])
                stats["signals"] += 1
                stats["second"] += int(q["family"] == "second")
                stats["abc"] += int(q["abc"])
    require(seen == table.keys())


def execution(tape, table, bank, stats):
    checked = set()
    for r in table.values():
        p = readplan(r)
        a, f = tape.prices(r["period"], p.symbol)
        tick = float(tape.meta[p.symbol]["tickSz"])
        i, j = np.searchsorted(a[:, 0], [p.end, p.expiry])
        cap = limit(a[:i], p.end)
        same(cap, r["volume_cap"])
        if not cap:
            continue
        stats["windows"] += 1
        require(np.array_equal(a[i - 15 : j, 0], np.arange(p.end - 900, p.expiry, 60)))
        hits = [
            z
            for z in a[i:j]
            if z[5] > 0 and p.side * ((z[2] if p.side == 1 else z[3]) - p.entry) >= 0
        ]
        d = p.side
        maximum = math.floor(
            (money(p.entry) * (d + money("0.0005"))) / money(tick)
        ) * money(tick)
        filled = bool(hits and money(hits[0][1]) * d <= maximum)

        def check(rule, e, plan, trace):
            require(filled and hits[0][0] == e["entry_time"])
            same(e["entry"], d * float(maximum))
            require(e["missing"] == 0 and not e["trim"])
            verify_clock(rule, e, plan, tick, a, f)
            path(dict(e, qty=1.0, net=e["unit"] * e["net_r"]), a, f, 1.0)
            require(all(d * (new - old) >= 0 for _, _, old, new, *_ in trace))
            stats["stops"] += len(trace)
            if rule == "reserve":
                stats["reserves"] += check_reserves(trace, p, e, a, f)
            stats[rule] += 1
            checked.add((rule, p.key))

        for rule, event in paths(r, tape.meta, a, f, check):
            require(bool(event) == filled and bank[rule].get(p.key) == event)
    require(checked == {(k, s) for k, v in bank.items() for s in v})


def verify(src, out):
    stats = Counter()
    rows = loadcsv(src / "plans.csv")
    table = {r["key"]: r for r in rows}
    require(len(rows) == len(table))
    report = json.loads((out / "results.json").read_text())
    bank = json.loads((out / "events.json").read_text())
    dual = json.loads((out / "dual.json").read_text())
    require(set(report) == {c + "_" + m for c in CASES for m in RULES})
    with StudyTape(src) as tape:
        signals(src, tape, table, stats)
        execution(tape, table, bank, stats)
        for name, info in report.items():
            case, mode = name.split("_")
            data = members(select(rows, case), mode)
            eligible = {r["key"] for r in data}
            require(audit(out, name, info, tape.meta) == info["audit"])
            items = loadcsv(out / (name + ".csv"))
            require(
                all(
                    r["key"] in eligible
                    for r in loadcsv(out / (name + "_decisions.csv"))
                )
            )
            total = info["sections"]["total"]
            for field in ("net", "stress", "risk", "red", "ambiguous"):
                same(total[field], math.fsum(float(r[field]) for r in items))
            for r in items:
                p = table[r["key"]]
                require(
                    int(r["score"]) == int(p["quality"])
                    and float(r["margin"]) <= float(p["volume_cap"]) + 1e-8
                )
                e = bank["green" if mode == "green" else "reserve"][r["key"]]
                for k, v in e.items():
                    require(r[k] == ("" if v is None else str(v)))
            stats["accounts"] += 1
            if "arrivals" in info:
                seq = prepare(data, "floor")[0]
                for ext, sample, mode in [
                    ("", info, "original"),
                    ("_dual", dual[case], "dual"),
                ]:
                    label = name + ext
                    stats["receipts"] += check_arrivals(
                        out, label, sample, table, tape, eligible
                    )
                    records = loadcsv(out / (label + "_receipts.csv"))
                    require(check_amounts(records, seq) == dual[case][mode])
                    for x in records:
                        require(
                            int(table[x["new"]]["quality"])
                            > int(table[x["old"]]["quality"])
                        )
    return dict(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for n in ("inputs", "out", "report"):
        cli.add_argument(n, type=Path)
    a = cli.parse_args()
    result = verify(a.inputs, a.out)
    print(result)
    with a.report.open("x") as f:
        json.dump(result, f, indent=1)
