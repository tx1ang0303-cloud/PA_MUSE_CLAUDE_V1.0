"""Second pass over exported account files. No access to strategy decisions in memory."""

import sys
from collections import defaultdict
from datetime import date as Date
from datetime import timedelta
from pathlib import Path
from statistics import median

from compare import export, loadcsv
from trend70_data import date
from trend91_signal import ARMS, check, choose
from verify_minute import require
from wave71_audit import close

KEYS = ["pool", "window", "mode", "arm"]


def key(r):
    return tuple(r[k] for k in KEYS)


def group(p, n):
    seq = defaultdict(list)
    for r in loadcsv(p / (n + ".csv")):
        seq[key(r)].append(r)
    return seq


def audit(k, r, ts, ds, mo, flags):
    h = dict(zip(KEYS, k))
    require(len(ts) == int(r["fills"]) and int(r["slots"]) <= 5)
    total = back = 0.0
    booked = defaultdict(float)
    for z in ts:
        s, t = z["s"], int(z["t"])
        stamp = flags[k[:2] + (s, t)]
        require(
            choose(k[-1], stamp) == z["exit_rule"]
            and stamp == int(z["confirmed"]) <= t <= int(z["start"]) < int(z["end"])
        )
        require((float(z["floor"]) - float(z["stop"])) * int(z["side"]) >= -1e-10)
        net = float(z["gross"]) - float(z["fees"]) - float(z["funding"])
        close(net, float(z["net"]))
        peak = float(z["peak"])
        lost = peak - net if peak > 0 else 0.0
        close(lost, float(z["back"]))
        total += net
        back += lost
        booked[int(z["end"])] += net
    close(total, float(r["net"]))
    close(back, float(r["back"]))
    start = Date.fromisoformat(date(int(ds[0]["t"]) - 86400))
    balance = 500.0
    marks = [500.0]
    months = defaultdict(float)
    for i, row in enumerate(ds):
        end = int(row["t"])
        require(end == int(ds[0]["t"]) + i * 86400)
        balance += sum(booked.pop(t) for t in list(booked) if t <= end)
        close(balance, float(row["settled"]))
        marks.append(float(row["equity"]))
        months[date(end - 1)[:7]] += marks[-1] - marks[-2]
        close(marks[-1] - marks[-2], float(row["change"]))
    close(marks[-1], 500.0 + total)
    require(not booked and len(mo) == len(months))
    for m in mo:
        close(float(m["net"]), months[m["month"]])
    end = start + timedelta(days=len(ds))
    rate = []
    detail = []
    b = 500.0
    for month, v in months.items():
        left = Date.fromisoformat(month + "-01")
        right = (left + timedelta(days=32)).replace(day=1)
        whole = int(start <= left and right <= end)
        change = 100 * v / b
        detail.append(dict(**h, month=month, whole=whole, opening=b, net=v, pct=change))
        if whole:
            rate.append(change)
        b += v
    row = dict(
        **h,
        complete=len(rate),
        up=sum(v > 0 for v in rate),
        loss=sum(v < 0 for v in rate),
        median=median(rate) if rate else "",
        best=max(rate, default=""),
        worst=min(rate, default=""),
        hit20=sum(v >= 20 for v in rate),
    )
    for size in (30, 91):
        z = [100 * (a / b - 1) for a, b in zip(marks[size:], marks)]
        row.update(
            {
                "n" + str(size): len(z),
                "up" + str(size): sum(v > 0 for v in z),
                "worst" + str(size): min(z, default=""),
                "best" + str(size): max(z, default=""),
            }
        )
    return row, detail


def scale(k, ts):
    # Post hoc diagnostics. Frozen quantities. Never a feasible replacement equity curve.
    values = defaultdict(list)
    for z in ts:
        values[date(int(z["start"]))[:7]].append(z)
    for name, seq in [("all", ts), *sorted(values.items())]:
        amounts = [float(z["net"]) for z in seq]
        booked = sum(max(0, v) for v in amounts)
        peaks = sum(max(0, float(z["peak"])) for z in seq)
        yield dict(zip(KEYS, k)) | {
            "entry_month": name,
            "n": len(seq),
            "plus": booked,
            "minus": sum(min(0, v) for v in amounts),
            "net": sum(amounts),
            "peaks": peaks,
            "nominal_median": median(float(z["nominal"]) for z in seq) if seq else "",
            "lots100": sum(float(z["lots"]) >= 100 for z in seq),
            "lots200": sum(float(z["lots"]) >= 200 for z in seq),
            "exposed_hours": sum((int(z["end"]) - int(z["start"])) / 3600 for z in seq),
        }


def main(src, prefix, dest):
    check()
    dest.mkdir()
    examples = loadcsv(prefix / "prefix.csv")
    require(len(examples) == 12 and sum(int(e["n"]) for e in examples) >= 12)
    flags = {
        (r["pool"], r["window"], r["s"], int(r["t"])): int(r["confirmed"])
        for r in loadcsv(src / "signals.csv")
    }
    accounts = group(src, "accounts")
    trades = group(src, "trades")
    days = group(src, "days")
    months = group(src, "months")
    require(set(accounts) == set(days) == set(months) and set(trades) <= set(accounts))
    tables = defaultdict(list)
    for k, grouped in accounts.items():
        require(len(grouped) == 1)
        r = grouped[0]
        stats, detail = audit(k, r, trades[k], days[k], months[k], flags)
        tables["stability"].append(stats)
        tables["returns"].extend(detail)
        tables["scale"].extend(scale(k, trades[k]))
        if k[-1] != "route":
            continue
        require(all(k[:3] + (a,) in accounts for a in ARMS))
        main = k[:2] in (
            ("joint", "full"),
            ("joint", "recent"),
            ("transfer", "year"),
        ) and k[2] in ("base", "stress")
        for arm in ("base", "bank"):
            ref = accounts[k[:3] + (arm,)][0]
            delta = {x: float(r[x]) - float(ref[x]) for x in ("net", "dd", "back")}
            passed = (
                delta["net"] > 1e-8
                and delta["dd"] <= 1e-8
                and delta["back"] <= 1e-8
                and float(r["ex2"]) > 0
                and float(r["net"]) > 0
                and int(r["partial_loss"]) == 0
            )
            tables["gates"].append(
                dict(zip(KEYS, k))
                | dict(
                    control=arm,
                    primary=int(main),
                    **delta,
                    ex2=r["ex2"],
                    partial_loss=r["partial_loss"],
                    passed=int(passed),
                )
            )
    gate = [g for g in tables["gates"] if g["primary"]]
    require(len(gate) == 12)
    for name, rows in tables.items():
        export(dest / (name + ".csv"), rows)
    print(
        "accounts, passed primary pairs, tests",
        len(accounts),
        sum(g["passed"] for g in gate),
        len(gate),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
