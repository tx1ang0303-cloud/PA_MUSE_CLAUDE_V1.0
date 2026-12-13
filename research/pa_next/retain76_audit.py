"""Independent reconstruction of execution opportunities, cash, order state and attribution."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_audit import align
from follow73_audit import test_phase
from retain76_trade import ARMS, CONTROLS, EPS, check
from trend70_data import RECENT, START, date
from value75_more import keep
from value75_panel import POOLS
from value75_run import batches
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_rank import DAY


def key(r):
    return tuple(r[k] for k in ("pool", "entry_rule", "window", "mode", "arm"))


def group(rows):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def match(root, study, roll):
    for folder, old, filename in [
        (study, "accounts", "accounts.csv"),
        (study, "accounts", "trades.csv"),
        (roll, "windows", "rolling.csv"),
    ]:
        # Compare every inherited column, not just ending equity.
        def wanted(file, entry, baseline):
            import csv

            with file.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if baseline:
                        if r["arm"] == entry:
                            yield r
                    elif r["arm"] == "base" and r.get("entry_rule", "drive") == entry:
                        r["arm"] = entry
                        yield r

        for entry in ("drive",) if old == "windows" else ("drive", "ref"):
            align(
                list(wanted(root / old / filename, entry, True)),
                list(wanted(folder / filename, entry, False)),
            )


def bootstrap(roll, months):
    rng = np.random.default_rng(76)
    ii = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, -1
    )[:, :22]
    expect = [date(s) for s in range(START, RECENT + 1, DAY)]
    for sample in POOLS:
        for mode in ("base", "stress"):
            for arm in ("guard", "base", "stair", "turn", "half"):
                z = [
                    r
                    for r in roll
                    if (r["pool"], r["mode"], r["arm"]) == (sample, mode, arm)
                ]
                require(
                    [r["start"] for r in z] == expect
                    and len(z) == 589
                    and max(int(r["slots"]) for r in z) <= 5
                )
                require(all(int(r["extended"]) == int(r["eligible"]) for r in z))
                x = np.array([float(r["pct"]) for r in z])
                series = months[sample, "drive", "full", mode, arm]
                require(
                    len(series) == 23
                    and series[0]["month"] == "2025-02"
                    and series[-1]["month"] == "2026-12"
                )
                m = np.array([float(r["net"]) for r in series[:-1]])
                money = m[ii].sum(axis=1)
                if arm == "guard":
                    base = money
                low, high = np.percentile(money, [2.5, 97.5])
                dl, dh = np.percentile(money - base, [2.5, 97.5])
                yield {
                    "pool": sample,
                    "mode": mode,
                    "arm": arm,
                    "positive": int(sum(x > 0)),
                    "median": np.median(x),
                    "minimum": min(x),
                    "start": z[x.argmin()]["start"],
                    "last": z[x.argmin()]["last"],
                    "max_dd": max(float(r["dd"]) for r in z),
                    "over": max(int(r["over"]) for r in z),
                    "months": int(sum(m > 0)),
                    "med_month": np.median(m),
                    "low_month": min(m),
                    "top_month": max(m),
                    "total": sum(m),
                    "low": low,
                    "high": high,
                    "delta_low": dl,
                    "delta_high": dh,
                }


def observe(z, data, mode):
    a, f = data
    width = 60 if "minute" in mode else 900
    d, start, end, part, request, bank, cross = [
        int(z[k]) for k in ("side", "start", "end", "part", "request", "bank", "cross")
    ]
    u, e, partial, price_risk = [
        float(z[k]) for k in ("u", "fill", "partial", "price_risk")
    ]
    close(price_risk, u * abs(e - float(z["stop"])))
    fee, slip = (0.0019, 0.0005) if "stress" in mode else (0.0014, 0)
    tape = a[a[:, 0].searchsorted(start) : a[:, 0].searchsorted(end)]
    carry = []
    for stamp, rate in f[
        f[:, 0].searchsorted(start, "right") : f[:, 0].searchsorted(end)
    ]:
        j = tape[:, 0].searchsorted(stamp) - 1
        while j >= 0 and tape[j, 5] <= 0:
            j -= 1
        require(j >= 0)
        carry.append(
            (stamp, u * d * rate * tape[j, 4] * (0.5 if part and part <= stamp else 1))
        )

    def val(x, t, opening=False):
        average = (partial + x) / 2 if part and part <= t else x
        paid = sum(c for stamp, c in carry if stamp < t or (opening and stamp == t))
        return u * (d * (average - e) - fee * (average + e)) - paid

    def following(j):
        while j < len(tape) and tape[j, 5] <= 0:
            j += 1
        if j < len(tape):
            return int(tape[j, 0]), tape[j, 1] * (1 - d * slip)
        return 0, 0.0

    if cross:
        t, price = following(tape[:, 0].searchsorted(cross))
        if t:
            require(z["tag"] == "crossed" and t + width == end)
            close(price, float(z["exit"]))
        else:
            require(z["tag"] == "mark")
    highest = possible = 0.0
    hit = False
    for j, b in enumerate(tape):
        dt = int(b[0]) + width
        if dt % 900 or dt >= end or b[5] <= 0:
            continue
        first = j + 1 - 900 // width
        if first < 0 or tape[first, 0] != dt - 900:
            continue
        mark = val(b[4], dt)
        previous = highest
        highest = max(highest, mark)
        if mark > 0:
            t, x = following(j + 1)
            if t:
                possible = max(possible, min(mark, val(x, t, True)))
        if request != dt:
            continue
        hit = True
        arm = z["arm"]
        require(
            arm in ("stair", "turn", "half") and (not int(z["be"]) or int(z["be"]) > dt)
        )
        close(mark, float(z["first_mark"]))
        close(highest if arm == "stair" else previous, float(z["first_high"]))
        require(
            float(z["first_high"])
            >= price_risk * (0.50 if arm == "half" else 0.25) - 1e-9
        )
        if arm == "stair":
            continue
        prev = first - 900 // width
        require(
            mark > 0
            and dt - 1800 > start
            and prev >= 0
            and tape[prev, 0] == dt - 1800
            and tape[first - 1, 5] > 0
        )
        left = tape[prev:first]
        right = tape[first : j + 1]
        left = left[left[:, 5] > 0]
        right = right[right[:, 5] > 0]
        limit = min(left[:, 3]) if d == 1 else max(left[:, 2])
        require(
            d * (b[4] - limit) < 0
            and d * (b[4] - right[0, 1]) < 0
            and d * (2 * b[4] - max(right[:, 2]) - min(right[:, 3])) <= 1e-10
        )
        if arm == "half":
            if bank:
                require(bank == part == t + width and z["trim"] == "harvest")
                close(partial, x)
            else:
                require(z["tag"] in ("gap_stop", "mark"))
    require(hit == bool(request) and (not bank or (z["arm"] == "half" and request)))
    close(highest, float(z["observed"]))
    close(possible, float(z["available"]))


def attribution(x, old, info, changes, pairs):
    gain = float(x["net"]) - float(old["net"])
    require(
        int(info["common"]) + int(info["omitted"]) == int(old["fills"]) == len(pairs)
    )
    require(int(info["common"]) + int(info["added"]) == int(x["fills"]))
    close(gain, float(info["gain"]))
    close(gain, sum(float(r["new"]) - float(r["old"]) for r in changes))
    close(float(old["net"]), sum(float(r["prior"]) for r in pairs))
    fixed = sum(float(r["net"]) - float(r["prior"]) for r in pairs)
    close(fixed, float(info["fixed_gain"]))
    close(fixed, float(info["profit_change"]) + float(info["loss_change"]))
    close(gain - fixed, float(info["reallocation"]))
    require(
        int(info["fixed_worse"])
        == sum(float(r["net"]) < min(0.0, float(r["prior"])) - EPS for r in pairs)
    )
    require(
        int(info["new_loss"])
        == sum(r["group"] == "added" and float(r["new"]) < -EPS for r in changes)
    )


def main(root, study, rolling, out):
    check()
    match(root, study, rolling)
    raw = loadcsv(study / "accounts.csv")
    accounts = {key(r): r for r in raw}
    trades = group(loadcsv(study / "trades.csv"))
    orders_log = group(loadcsv(study / "orders.csv"))
    months = group(loadcsv(study / "months.csv"))
    days = group(loadcsv(study / "days.csv"))
    pairs = group(loadcsv(study / "paired.csv"))
    changes = group(loadcsv(study / "changes.csv"))
    impact = {key(r): r for r in loadcsv(study / "impact.csv")}
    rolls = loadcsv(rolling / "rolling.csv")
    require(len(raw) == len(accounts) == 736 and len(rolls) == 17670)
    checked = 0
    gates = []
    for sample in POOLS:
        for w, ps, data, specs, lo, hi, modes in batches(
            root / "baseline", root / "outside", sample
        ):
            print(sample, w, flush=True)
            plans = {(p.s, p.t): p for p in ps}
            for entry, arms in (("drive", ARMS), ("ref", CONTROLS)):
                for mode, kw in modes.items():
                    for arm in arms:
                        k = sample, entry, w, mode, arm
                        x = accounts[k]
                        z = trades[k]
                        journal = orders_log[k]
                        orders(journal, len(z))
                        for event in journal:
                            if event["action"] == "pending":
                                q = plans[event["s"], int(event["decision"])]
                                require(
                                    keep(q, entry)
                                    and int(event["t"]) == q.t + kw.get("delay", 0)
                                )
                        require(len(z) == int(x["fills"]))
                        close(float(x["net"]), sum(float(r["net"]) for r in z))
                        close(float(x["net"]), sum(float(r["net"]) for r in months[k]))
                        if k in days:
                            close(float(x["net"]), float(days[k][-1]["equity"]) - 500)
                        for r in z:
                            p = plans[r["s"], int(r["t"])]
                            require(
                                keep(p, entry)
                                and lo <= p.t
                                and p.t + kw.get("delay", 0) <= int(r["start"])
                                and int(r["end"]) <= hi
                            )
                            close(float(r["entry"]), p.entry)
                            close(float(r["stop"]), p.stop)
                            ledger(r, specs[p.s], data[p.s], mode)
                            test_phase(dict(r, arm="extend"), data[p.s], mode)
                            observe(r, data[p.s], mode)
                            checked += 1
                        if arm == "base":
                            continue
                        y = impact[k]
                        original = accounts[
                            (*k[:-1], "base" if arm == "guard" else "guard")
                        ]
                        attribution(x, original, y, changes[k], pairs[k])
                        if arm == "guard":
                            continue
                        if w in ("full", "recent") and mode in ("base", "stress"):
                            tests = {
                                "positive": float(x["net"]) > 0,
                                "profit": float(y["gain"]) >= -1e-8,
                                "dd": float(x["dd"]) <= float(original["dd"]) + 1e-8,
                                "back": float(x["back"])
                                <= float(original["back"]) + 1e-8,
                                "worse": int(y["worse"]) == 0,
                                "fixed": int(y["fixed_worse"]) == 0,
                                "extra": int(y["new_loss"]) == 0,
                                "protected": int(x["tp_loss"]) == 0,
                                "budget": int(x["over"]) == 0,
                            }
                            gates.append(
                                dict(
                                    pool=sample,
                                    entry_rule=entry,
                                    window=w,
                                    mode=mode,
                                    arm=arm,
                                    **tests,
                                    passed=all(tests.values()),
                                )
                            )
    require(checked == sum(map(len, trades.values())) and len(gates) == 48)
    out.mkdir()
    export(out / "summary.csv", list(bootstrap(rolls, months)))
    export(out / "acceptance.csv", gates)
    counts = {
        "changes": sum(map(len, changes.values())),
        "accounts": len(accounts),
        "fills": checked,
        "events": sum(map(len, orders_log.values())),
        "pairs": sum(map(len, pairs.values())),
        "rolling": len(rolls),
        "gates": len(gates),
    }
    export(out / "audit.csv", [counts])
    print(counts)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
