"""Independent reconstruction of execution opportunities, cash, order state and attribution."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_audit import align
from follow73_audit import test_phase
from protect80_trade import ARMS, check
from regime79_panel import panels
from retain76_audit import attribution, observe
from trend70_data import RECENT, START, date
from value75_more import keep
from value75_panel import POOLS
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
    import csv

    for folder, old, file in (
        (study, "accounts", "accounts"),
        (study, "accounts", "trades"),
        (roll, "rolling", "rolling"),
    ):

        def read(path):
            with path.open(encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    if r["arm"] == "guard" and r.get("route", "free") == "free":
                        yield r

        checked = 0
        for x, y in zip(
            read(root / old / (file + ".csv")),
            read(folder / (file + ".csv")),
            strict=True,
        ):
            common = x.keys() & y.keys()
            require(len(common) >= min(len(x), len(y)) - 5)
            align([{k: x[k] for k in common}], [y])
            checked += 1
        require(checked > 0)


def bootstrap(roll, months, variants=ARMS, entry="drive"):
    rng = np.random.default_rng(80)
    ii = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, -1
    )[:, :22]
    expect = [date(s) for s in range(START, RECENT + 1, DAY)]
    for sample in POOLS:
        for mode in ("base", "stress"):
            for arm in variants:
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
                series = months[sample, entry, "full", mode, arm]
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


def independent(z, data, mode, tick, cache):
    """Rebuild all eligible completed windows, including trades with no action."""
    from math import ceil, floor

    a, f = data
    variant = z["arm"]
    typ = {
        "split": {"crypto": "trail", "stock": "reject"},
        "inverse": {"stock": "trail", "crypto": "reject"},
    }.get(variant, {}).get(z["m"], variant)
    width = 60 if "minute" in mode else 900
    span = 3600 if variant == "slow" else 900
    d, start, end, part, req, bank, be, active, watch = [
        int(z[k])
        for k in (
            "side",
            "start",
            "end",
            "part",
            "request",
            "bank",
            "be",
            "active",
            "watch",
        )
    ]
    original = float(z["stop"])
    stop = original
    e = float(z["fill"])
    u = float(z["u"])
    fee, slip = (0.0019, 0.0005) if "stress" in mode else (0.0014, 0.0)
    hits = []
    moves = []
    first_half = 0

    def net(x, t):
        k, j = f[:, 0].searchsorted([start + 1, t])
        carry = 0.0
        for stamp, rate in f[k:j]:
            m = a[:, 0].searchsorted(stamp) - 1
            while a[m, 5] <= 0:
                m -= 1
            require(a[m, 0] >= start)
            carry += rate * a[m, 4]
        return u * (d * (x - e - carry) - fee * (x + e))

    until = min(v for v in (end, be, part, active) if v)
    if typ != "guard":
        for t in range((start // span + 7) * span, until, span):
            index = z["s"], d, span, t
            if index not in cache:
                cache[index] = geometry(a, d, width, span, t)
            signal = cache[index]
            if not signal:
                continue
            op, top, bottom, price = signal
            money = net(price, t)
            if money <= 0 or typ not in ("blend", "slow", op):
                continue
            if op == "trail":
                units = d * bottom / tick - d
                x = round(
                    tick * (floor(units + 1e-7) if d == 1 else ceil(units - 1e-7)), 12
                )
                if (
                    min(x, d * (x - stop)) <= 0
                    or d * (price - x) < tick * (1 - 1e-7)
                    or net(x * (1 - slip * d), t) < 0
                ):
                    continue
                stop = x
                moves.append((t, x))
            else:
                close(float(z["first_mark"]), money)
                first_half = t
            hits.append((t, op, top * d, bottom * d, price))
            if first_half:
                break
    actual = [tuple(q.split("@")) for q in z["revisions"].split("|") if q]
    require(len(moves) == int(z["moves"]) == len(actual))
    for (t, x), (stamp, value) in zip(moves, actual, strict=True):
        require(t == int(stamp))
        close(x, float(value))
    require(d * (float(z["floor"]) - stop) >= -1e-10 and first_half == req)
    if hits:
        t, op, top, low, price = hits[0]
        require(watch == t and op == z["state"])
        for field, v in (("test_line", top), ("test_low", low), ("hit_price", price)):
            close(float(z[field]), v)
    else:
        require(not watch and z["state"] == "")
    if req:
        j = a[:, 0].searchsorted(req)
        while j < len(a) and a[j, 0] < end and a[j, 5] <= 0:
            j += 1
        if j == len(a) or a[j, 0] >= end:
            require(z["tag"] == "mark" and not bank)
        elif d * (a[j, 1] - stop) <= 0:
            require(not bank and z["tag"] == "gap_stop" and a[j, 0] + width == end)
        else:
            require(bank == part == a[j, 0] + width and z["trim"] == "harvest")
            close(float(z["partial"]), a[j, 1] * (1 - d * slip))
            if end > part:
                require(int(z["wanted_at"]) == part and float(z["wanted"]) == 0)
    else:
        require(not bank and z["trim"] != "harvest")


def geometry(a, d, width, span, t):
    i, j = a[:, 0].searchsorted([t - 6 * span, t])
    b = a[i:j]
    if len(b) * width != 6 * span or (b[:, 5] <= 0).any():
        return None
    raw = b.reshape(6, -1, 6)
    o = d * raw[:, 0, 1]
    c = d * raw[:, -1, 4]
    h = (d * raw[:, :, 2 if d > 0 else 3]).max(1)
    l = (d * raw[:, :, 3 if d > 0 else 2]).min(1)
    k = 4 - h[:5][::-1].argmax()
    if k >= 3:
        return None
    bottom = min(l[k + 1 : 5])
    if bottom >= l[k] and np.all(np.diff(c[k:5]) >= 0):
        return None
    if c[5] > h[k] and c[5] > o[5] and c[5] >= (h[5] + l[5]) / 2:
        op = "trail"
    elif c[5] < o[5] and c[5] < h[k] <= h[5] and c[5] <= (h[5] + l[5]) / 2:
        op = "reject"
    else:
        return None
    return op, h[k], bottom, d * c[5]


def breakdown(k, control, rows, stats):
    sample, entry, w, mode, arm = k
    for x, p in zip(control, rows, strict=True):
        require(
            x["s"] == p["s"]
            and x["start"] == p["start"]
            and x["side"] == p["side"]
            and x["m"] == p["market"]
        )
        close(float(x["net"]), float(p["prior"]))
        if not int(p["watch"]):
            close(float(p["gain"]), 0)
        else:
            require(int(p["watch"]) < int(x["end"]))
    for field, expected in (("fixed_saved", "saved"), ("fixed_added", "added_loss")):
        require(int(stats[field]) == sum(int(r[expected]) for r in rows))
    for m in ("all", "stock", "crypto"):
        bucket = [p for p in rows if m in ("all", p["market"])]
        for typ in ("all", "trail", "reject"):
            z = [p for p in bucket if typ in ("all", p["state"])]
            old_loss = [p for p in z if float(p["prior"]) < -1e-9]
            old_win = [p for p in z if float(p["prior"]) >= -1e-9]
            turned = [p for p in old_loss if float(p["prior_peak"]) > 0]

            def money(rs, key):
                return sum(float(p[key]) for p in rs)

            yield {
                "pool": sample,
                "entry_rule": entry,
                "window": w,
                "mode": mode,
                "arm": arm,
                "market": m,
                "first": typ,
                "fills": len(z),
                "affected": sum(bool(int(p["watch"])) for p in z),
                "net": money(z, "net"),
                "gain": money(z, "gain"),
                "loss_gain": money(old_loss, "gain"),
                "win_gain": money(old_win, "gain"),
                "hurt": sum(float(p["gain"]) < -1e-9 for p in old_win),
                "flip_old": len(turned),
                "flip_acted": sum(bool(int(p["watch"])) for p in turned),
                "flip_saved": sum(int(p["saved"]) for p in turned),
                "flip_new": sum(
                    float(p["peak"]) > 0 and float(p["net"]) < -1e-9 for p in z
                ),
                "new_loss": sum(int(p["added_loss"]) for p in z),
                "worse": sum(int(p["worse"]) for p in z),
                "back_change": money(z, "back") - money(z, "old_back"),
            }


def main(root, study, rolling, out):
    check()
    match(root, study, rolling)
    groups = (("drive", ARMS), ("ref", ARMS))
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
    require(len(raw) == len(accounts) == 1456 and len(rolls) == 24738)
    checked = 0
    gates = []
    episodes = []
    for sample in POOLS:
        for w, ps, _, data, specs, lo, hi, modes in panels(
            root / "raw/baseline", root / "raw/outside", root / "fresh", sample
        ):
            cache = {}
            print(sample, w, flush=True)
            plans = {(p.s, p.t): p for p in ps}
            for entry, arms in groups:
                selection = entry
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
                                    keep(q, selection)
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
                                keep(p, selection)
                                and lo <= p.t
                                and p.t + kw.get("delay", 0) <= int(r["start"])
                                and int(r["end"]) <= hi
                            )
                            close(float(r["entry"]), p.entry)
                            close(float(r["stop"]), p.stop)
                            ledger(r, specs[p.s], data[p.s], mode)
                            test_phase(dict(r, arm="extend"), data[p.s], mode)
                            independent(
                                r, data[p.s], mode, float(specs[p.s]["tickSz"]), cache
                            )
                            observe(dict(r, request="0", bank="0"), data[p.s], mode)
                            checked += 1
                        if arm == "guard":
                            continue
                        y = impact[k]
                        baseline = k[:-1] + ("guard",)
                        original = accounts[baseline]
                        attribution(x, original, y, changes[k], pairs[k])
                        episodes.extend(breakdown(k, trades[baseline], pairs[k], y))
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
    require(checked == sum(map(len, trades.values())) and len(gates) == 144)
    out.mkdir()
    export(
        out / "summary.csv", list(bootstrap(rolls, months, groups[0][1], groups[0][0]))
    )
    export(out / "acceptance.csv", gates)
    export(out / "episodes.csv", episodes)
    counts = {
        "episodes": len(episodes),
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
