"""Second pass over exported account files. No access to strategy decisions in memory."""

import sys
from collections import defaultdict
from datetime import date as Date
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from statistics import median

from boost92_size import ARMS, check
from compare import export, loadcsv
from trend70_data import date
from value75_panel import panel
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


def audit(k, r, ts, ds, mo):
    h = dict(zip(KEYS, k))
    require(len(ts) == int(r["fills"]) and int(r["slots"]) <= 5)
    total = back = 0.0
    booked = defaultdict(float)
    for z in ts:
        _s, t = z["s"], int(z["t"])
        require(t <= int(z["start"]) < int(z["end"]))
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


def decompose(r, o, x):
    p, stop, d, u, N = map(
        float, [r[k] for k in ("entry", "stop", "side", "u", "nominal")]
    )
    base, reserve, account = map(float, [o[k] for k in ("base", "reserve", "nominal")])
    a = p * (1 + d * 0.0005)
    b = (stop - d * 0.02 * p) * (1 - d * 0.0005)
    m = max(a, p)
    direct = d * (p - stop) * u
    gap = 0.02 * p * u
    slip = (0.0005 * p + 0.0005 * (stop - d * 0.02 * p)) * u
    fees = 0.0019 * (a + b) * u
    risk = direct + gap + slip + fees
    close(risk, float(r["risk"]))
    close(risk, float(o["risk"]))
    close(N, u * m)
    room = {
        "single": 0.0025 * base,
        "portfolio": 0.0125 * base - reserve + risk,
        "nominal": (0.9 * base - account + N) * risk / N,
    }
    cap = min(room.values())
    two = 2 * float(x["lotSz"]) * float(x["ctVal"])
    require(risk <= cap + 1e-7 and cap <= risk + risk / u * two + 1e-7)

    def fits(n):
        q = Decimal(n)
        return int(
            q >= 2 * Decimal(x["minSz"])
            and q % (2 * Decimal(x["lotSz"])) == 0
            and n * float(x["ctVal"]) * risk / u <= cap + 1e-10
        )

    return {
        k: r[k]
        for k in [
            *KEYS,
            "s",
            "t",
            "m",
            "entry",
            "stop",
            "lots",
            "nominal",
            "risk",
            "net",
        ]
    } | {
        "base": base,
        "stop_pct": 100 * d * (p - stop) / p,
        "direct": direct,
        "shock": gap,
        "slip": slip,
        "fees": fees,
        "binding": min(room, key=room.get),
        "use": 100 * risk / (base * 0.0025),
        "raw_nominal": N * cap / risk,
        "account": account,
        "account_pct": 100 * account / base,
        "fit100": fits(100),
        "fit200": fits(200),
        "risk100": risk * 100 / float(r["lots"]),
        "risk200": risk * 200 / float(r["lots"]),
    }


def main(parent, src, review, dest):
    check()
    dest.mkdir()
    _, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    ac = group(src, "accounts")
    trades = group(src, "trades")
    days = group(src, "days")
    mo = group(src, "months")
    orders = group(src, "orders")
    seen = group(review, "verified")
    out = defaultdict(list)
    require(set(ac) == set(days) == set(mo) and set(trades) <= set(ac))
    for k, g in ac.items():
        h = dict(zip(KEYS, k))
        require(len(g) == 1)
        v = g[0]
        ts = trades[k]
        require(
            len(seen[k]) == int(v["proposed"])
            and sum(t["add_status"] == "filled" for t in seen[k]) == int(v["additions"])
        )
        stats, returns = audit(k, v, ts, days[k], mo[k])
        out["stability"].append(stats)
        out["returns"].extend(returns)
        parent_key = (*k[:3], "bank")
        ref = ac[parent_key][0]
        before = {(r["s"], r["t"]): float(r["net"]) for r in trades[parent_key]}
        worse = new = 0
        for z in ts:
            net = float(z["net"])
            start = before.get((z["s"], z["t"]), 0)
            if net < min(0, start) - 1e-8:
                if start < 0:
                    worse += 1
                else:
                    new += 1
        if k[-1] == "bank":
            pending = {
                (r["s"], r["decision"]): r
                for r in orders[k]
                if r["action"] == "pending"
            }
            sizes = [decompose(r, pending[r["s"], r["t"]], specs[r["s"]]) for r in ts]
            out["sizing"].extend(sizes)

            def med(field, seq=sizes):
                return median(float(r[field]) for r in seq) if seq else 0

            out["limits"].append(
                h
                | {
                    "n": len(sizes),
                    "stop_pct": med("stop_pct"),
                    "nominal": med("nominal"),
                    "unrounded": med("raw_nominal"),
                    "risk_use": med("use"),
                    "risk": med("risk"),
                    "single": sum(t["binding"] == "single" for t in sizes),
                    "peak_commitment": max(
                        [float(r["nominal"]) for r in pending.values()], default=0
                    ),
                    "fit100": sum(r["fit100"] for r in sizes),
                    "fit200": sum(r["fit200"] for r in sizes),
                    "direct": sum(t["direct"] for t in sizes),
                    "gap": sum(t["shock"] for t in sizes),
                    "fees": sum(t["fees"] for t in sizes),
                    "slip": sum(t["slip"] for t in sizes),
                }
            )
            continue
        require(k[-1] in ARMS)
        main = (
            k[:2]
            in (
                ("joint", "full"),
                ("joint", "recent"),
                ("annual", "year"),
                ("transfer", "year"),
            )
            and k[2] in ("base", "stress")
        ) or (k[:2] == ("joint", "common") and "minute" in k[2])
        delta = {n: float(v[n]) - float(ref[n]) for n in ("net", "dd", "back")}
        gain = sum(float(r["add_net"]) for r in ts)
        close(gain, float(v["gained"]))
        passed = (
            delta["net"] > 1e-8
            and gain > 1e-8
            and delta["dd"] <= 1e-8
            and delta["back"] <= 1e-8
            and min(float(v["net"]), float(v["ex2"])) > 0
            and new
            + worse
            + int(v["partial_loss"])
            + int(v["add_loss"])
            + int(v["over"])
            == 0
        )
        out["gates"].append(
            h
            | dict(
                main=int(main),
                **delta,
                direct=gain,
                other=delta["net"] - gain,
                new=new,
                worse=worse,
                passed=int(passed),
            )
        )
    for name, seq in out.items():
        export(dest / (name + ".csv"), seq)
    for arm in ARMS[1:]:
        rows = [r for r in out["gates"] if r["main"] and r["arm"] == arm]
        require(len(rows) == 10)
        print(arm, sum(r["passed"] for r in rows), len(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
