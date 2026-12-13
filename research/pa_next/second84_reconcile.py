"""Independent cost and two-leg checks. No use of PnL in pattern classification."""

import csv
import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from compare import export, loadcsv
from early83_audit import impact
from scale81_audit import group, key
from second84_cost import ARCS, COST, confirm
from second84_minute import load
from second84_signal import ARMS, choose, generate
from trend70_data import JOIN, LAST, START
from value75_panel import POOLS, panel
from verify_minute import require
from wave71_audit import close, orders


def audit_shape(p, raw, g):
    a = raw[p.s][0]
    j, k = a[:, 0].searchsorted([p.pole_time, p.t])
    d = p.side

    def range_hour(block):
        valid = [r for r in block if r[5] > 0]
        return max(d * r[2 if d == 1 else 3] for r in valid), min(
            d * r[3 if d == 1 else 2] for r in valid
        )

    bars = [range_hour(a[i : i + 4]) for i in range(j, k, 4)]
    turn = next(
        i
        for i in range(1, len(bars))
        if bars[i][0] > bars[i - 1][0]
        and any(bars[t][1] < bars[t - 1][1] for t in range(1, i))
    )
    require(p.recovery == p.pole_time + turn * 3600)
    j2 = next(i for i in range(turn + 1, len(bars)) if bars[i][1] < bars[i - 1][1])
    first = min(l for _, l in bars[:turn])
    second = min(l for _, l in bars[j2:])
    x = bars[0][0] - first
    y = max(h for h, _ in bars[turn:]) - second
    for name, amount in (
        ("first", d * first),
        ("second", d * second),
        ("length_a", x),
        ("length_b", y),
        ("ratio", y / x),
    ):
        close(float(g[name]), amount)
    equal = 0.5 <= y / x <= 2
    for name, ok in [
        ("even", equal),
        ("higher", equal and second > first),
        ("reclaim", equal and second < first < d * a[k - 1, 4]),
    ]:
        require(g[name] == str(bool(ok)))


def cash(r, info, path, fee):
    e, v, u = map(float, [r["fill"], r["exit"], r["u"]])
    d = int(r["side"])
    q = Decimal(r["lots"]) / 2
    require(q % Decimal(str(info["lotSz"])) == 0 and q >= Decimal(str(info["minSz"])))
    close(u, float(2 * q) * float(info["ctVal"]))
    start, end, part = map(int, [r["start"], r["end"], r["part"]])
    require(
        0 <= start - int(r["t"]) < (3600 if int(r["attempt"]) else 28800)
        and end > start
        and d * (float(r["floor"]) - float(r["stop"])) >= 0
    )
    if part:
        require(start < part <= end)
        v = (v + float(r["partial"])) / 2
    gross = d * (v - e) * u
    paid = fee * (e + v) * u / 10000
    a, f = path
    carry = 0
    left, right = f[:, 0].searchsorted([start + 1, end])
    for t, rate in f[left:right]:
        j = a[:, 0].searchsorted(t) - 1
        while a[j, 5] <= 0:
            j -= 1
        require(a[j, 0] >= start)
        carry += rate * a[j, 4] * d * u * (0.5 if part and part <= t else 1.0)
    for name, x in (
        ("gross", gross),
        ("fees", paid),
        ("funding", carry),
        ("net", gross - paid - carry),
    ):
        close(float(r[name]), x)
    return (e + v) * u


def main(parent, minutes, source, extra, dest):
    confirm()
    prior = {key(r): r for r in loadcsv(source / "accounts.csv")}
    acc = {key(r): r for r in loadcsv(extra / "accounts.csv")}
    labels = {
        (r["pool"], r["s"], int(r["t"])): r for r in loadcsv(extra / "geometry.csv")
    }
    grouped = defaultdict(list)
    for x in loadcsv(extra / "changes.csv"):
        grouped[key(x), x["against"]].append(x)
    ts = group(loadcsv(extra / "trades.csv"))
    m = group(loadcsv(extra / "months.csv"))
    days = group(loadcsv(extra / "days.csv"))
    tabs = defaultdict(list)
    total = events = signals = 0
    for pool in POOLS:
        print(pool, flush=True)
        raw, specs, ranks = panel(parent / "raw/baseline", parent / "raw/outside", pool)
        ps = generate(raw, specs, ranks, START, LAST)
        for p in choose(ps, "second"):
            audit_shape(p, raw, labels[pool, p.s, p.t])
            signals += 1
        fine = load(
            parent,
            minutes,
            raw,
            [p for arm in ARMS for p in choose(ps, arm) if p.t < JOIN],
        )
        with (extra / "orders.csv").open(encoding="utf-8-sig", newline="") as f:
            log = group(r for r in csv.DictReader(f) if r["pool"] == pool)
        for k, b in acc.items():
            if k[0] != pool:
                continue
            _, _, w, mode, arm = k
            head = {
                "pool": pool,
                "entry_rule": "drive",
                "window": w,
                "mode": mode,
                "arm": arm,
            }
            data = fine if "minute" in mode else raw
            fee = COST[mode]["fee"] if mode in COST else 19 if "stress" in mode else 14
            z = ts[k]
            orders(log[k], len(z))
            events += len(log[k])
            total += len(z)
            require(int(b["fills"]) == len(z))
            volume = sum(cash(r, specs[r["s"]], data[r["s"]], fee) for r in z)
            close(float(b["fee"]), fee * volume / 10000)
            for name in ("gross", "net", "funding", "back"):
                close(float(b[name]), sum(float(r[name]) for r in z))
            net = float(b["net"])
            close(net, sum(float(x["net"]) for x in m[k]))
            if days[k]:
                close(net, float(days[k][-1]["equity"]) - 500)
            if mode in COST:
                ref = prior[(*k[:3], "base", arm)]
                static = float(ref["net"]) + float(ref["fee"]) * (1 - fee / 14)
                tabs["fees"].append(
                    dict(
                        **head,
                        bp=fee,
                        rerun=net,
                        static=static,
                        paths=net - static,
                        volume=volume,
                        old_net=ref["net"],
                        fills=len(z),
                    )
                )
            elif arm.startswith("omit_"):
                require(
                    not any(r["s"] == "RDW" for r in log[k])
                    and int(b["gaps"]) == int(b["gap_pending"]) == 0
                )
                ref = prior[(*k[:-1], arm[5:])]
                tabs["excluded"].append(
                    dict(
                        **head,
                        prior=ref["net"],
                        net=net,
                        delta=net - float(ref["net"]),
                        gaps=ref["gaps"],
                    )
                )
            elif arm in ARCS:
                for against in ("guard", "clock"):
                    idx = (*k[:-1], against)
                    old = acc[idx]
                    delta = impact(grouped[k, against], ts[idx], z)
                    close(net - float(old["net"]), delta["gain"])
                    tags = dict(**head, against=against)
                    tabs["impact"].append(dict(**tags, **delta))
                    if w == "common":
                        continue
                    tests = {
                        "positive": net > 0,
                        "profit": delta["gain"] >= -1e-8,
                        "dd": float(b["dd"]) <= float(old["dd"]) + 1e-8,
                        "back": float(b["back"]) <= float(old["back"]) + 1e-8,
                        "clean": not (
                            delta["worse"] + delta["turned"] + delta["fresh"]
                        ),
                        "protected": int(b["tp_loss"]) == 0,
                        "budget": int(b["over"]) == 0,
                    }
                    tabs["acceptance"].append(
                        dict(**tags, **tests, passed=all(tests.values()))
                    )
            else:
                ref = prior[k]
                for field in (
                    "net",
                    "fee",
                    "dd",
                    "back",
                    "fills",
                    "slots",
                    "tp_loss",
                    "be_loss",
                    "over",
                ):
                    close(float(ref[field]), float(b[field]))
        del log, raw, fine
    require(
        len(acc) == 480
        and len(tabs["fees"]) == 144
        and len(tabs["excluded"]) == 192
        and len(tabs["acceptance"]) == 96
        and len(labels) == signals
    )
    report = {
        "accounts": len(acc),
        "trades": total,
        "events": events,
        "geometry": signals,
        "gates": len(tabs["acceptance"]),
    }
    tabs["audit"].append(report)
    dest.mkdir()
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    print(report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
