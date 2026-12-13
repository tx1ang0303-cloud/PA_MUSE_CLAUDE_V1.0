"""Check geometry using only historical prints, then reconcile cash and orders."""

import sys
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

import numpy as np

from channel82_diag import breakdown, shuffle, summarize
from channel82_signal import ARMS, check
from compare import export, loadcsv
from follow73_audit import test_phase
from regime79_panel import panels
from retain76_audit import observe
from scale81_audit import group, key, match
from trend70_data import RECENT, START, date
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_rank import DAY


def bootstrap(roll, months, variants=ARMS, entry="drive"):
    rng = np.random.default_rng(82)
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


def independently(p, data, s):
    # Go back to individual prints. The final print may be a stale zero-volume quote.
    a = data[p.s][0]
    j = a[:, 0].searchsorted(p.t, side="left")
    window = a[j - 304 : j]
    require(
        len(window) == 304
        and np.all(window[:, 0] == np.arange(p.t - 304 * 900, p.t, 900))
    )
    d = p.side
    h = []
    lo = []
    inactive = False
    for group4 in window.reshape(19, 16, 6):
        rows = [r for r in group4 if r[5] > 0]
        if not rows:
            rows = [group4[0]]
            inactive = True
        h.append(max(d * r[2 if d == 1 else 3] for r in rows))
        lo.append(min(d * r[3 if d == 1 else 2] for r in rows))
    k = max(i for i, l in enumerate(lo[:-1]) if l == min(lo[:-1]))
    peaks = []
    for i in range(max(k + 1, 2), 17):
        if max(h[k:i]) < h[i] and all(
            v < h[i] for v in (h[i - 2], h[i - 1], h[i + 1], h[i + 2])
        ):
            peaks.append(i)
    require(int(s["side"]) == d and int(s["pushes"]) == len(peaks) == p.pushes)
    status = "early" if len(peaks) < 2 else "inactive" if inactive else "known"
    require(s["status"] == status)
    if status != "known":
        return set(ARMS)
    i, j = peaks[-2:]
    require((i, j) == (int(s["first"]), int(s["second"])))

    def dec(x):
        return Decimal(str(float(x))).quantize(Decimal("0.000000000001"))

    a, b, c, e = map(dec, [h[i], h[j], d * rows[-1][4], h[-1]])
    projected = b + (b - a) * Decimal(18 - j) / Decimal(j - i)
    for field, v in [
        ("a", a),
        ("b", b),
        ("close", c),
        ("edge", e),
        ("line", projected),
    ]:
        close(float(v) * d, float(s[field]))
    reduced = e + a < 2 * b
    wick = c <= projected < e
    slow = reduced and c <= projected
    for label, t in (("shrinking", reduced), ("wick", wick), ("slow", slow)):
        require(str(t) == s[label])
    result = {"guard"}
    if not reduced:
        result.add("stair")
    if not wick:
        result.add("wick")
    if not slow:
        result.add("slow")
    result.add("protect" if not wick and not slow else "opposite")
    return result


def verify(control, source, rolling, dest):
    check()
    match(control, source, rolling)

    def records(n):
        return loadcsv(source / (n + ".csv"))

    accounts = {key(r): r for r in records("accounts")}
    impact = {key(r): r for r in records("impact")}
    fills, journal, months, days, changes = [
        group(records(n)) for n in ("trades", "orders", "months", "days", "changes")
    ]
    signals = defaultdict(dict)
    for s in records("signals"):
        gs = signals[s["pool"], s["window"]]
        ix = (s["s"], int(s["t"]))
        require(ix not in gs)
        gs[ix] = s
    checked = 0
    done = set()
    tabs = defaultdict(list)
    for pool in POOLS:
        for w, ps, original, data, specs, lo, hi, modes in panels(
            control / "raw/baseline", control / "raw/outside", control / "fresh", pool
        ):
            print(pool, w, flush=True)
            plans = {(p.s, p.t): p for p in ps if lo <= p.t < hi}
            geom = signals[pool, w]
            require(plans.keys() == geom.keys())
            approved = {
                i: independently(p, original, geom[i]) for i, p in plans.items()
            }
            for entry in ("drive", "ref"):
                choices = {
                    arm: {
                        i: arm in approved[i]
                        for i, p in plans.items()
                        if keep(p, entry)
                    }
                    for arm in ARMS
                }
                for mode, kw in modes.items():
                    for arm in ARMS:
                        ix = pool, entry, w, mode, arm
                        require(ix not in done)
                        done.add(ix)
                        panel = {
                            "pool": pool,
                            "entry_rule": entry,
                            "window": w,
                            "mode": mode,
                            "arm": arm,
                        }
                        x = accounts[ix]
                        z = fills[ix]
                        ok = choices[arm]
                        require(
                            len(z) == int(x["fills"])
                            and int(x["slots"]) <= 5
                            and int(x["candidates"]) == sum(ok.values())
                        )
                        orders(journal[ix], len(z))
                        for r in journal[ix]:
                            if r["action"] == "pending":
                                require(
                                    ok[r["s"], int(r["decision"])]
                                    and int(r["t"])
                                    == int(r["decision"]) + kw.get("delay", 0)
                                )
                        for r in z:
                            pos = r["s"], int(r["t"])
                            p = plans[pos]
                            require(
                                ok[pos]
                                and int(r["start"]) >= p.t + kw.get("delay", 0)
                                and int(r["end"]) <= hi
                            )
                            for field, v in (
                                ("entry", p.entry),
                                ("stop", p.stop),
                                ("score", p.score),
                            ):
                                close(float(r[field]), v)
                            bars = data[p.s]
                            ledger(r, specs[p.s], bars, mode)
                            test_phase(dict(r, arm="extend"), bars, mode)
                            observe(r, bars, mode)
                            checked += 1
                        for field in ("gross", "net", "back", "funding"):
                            close(sum(float(r[field]) for r in z), float(x[field]))
                        close(sum(float(r["net"]) for r in months[ix]), float(x["net"]))
                        close(float(x["before"]) + float(x["after"]), float(x["net"]))
                        if w in ("full", "recent"):
                            close(float(days[ix][-1]["equity"]) - 500, float(x["net"]))
                        if arm == "guard":
                            ref, prior = x, z
                            continue
                        y = impact[ix]
                        close(float(x["net"]) - float(ref["net"]), float(y["gain"]))
                        path = summarize(panel, prior, z, ok, changes[ix], y)
                        tabs["stages"].extend(breakdown(panel, path))
                        if w not in ("full", "recent") or mode not in (
                            "base",
                            "stress",
                        ):
                            continue
                        shuffled = shuffle(path)
                        close(shuffled["actual"], float(y["fixed_gain"]))
                        tabs["shuffle"].append(dict(**panel, **shuffled))
                        gates = {
                            "positive": float(x["net"]) > 0,
                            "profit": float(y["gain"]) >= -1e-8,
                            "dd": float(x["dd"]) <= float(ref["dd"]) + 1e-8,
                            "back": float(x["back"]) <= float(ref["back"]) + 1e-8,
                            "no_worse": int(y["worse"])
                            + int(y["lost"])
                            + int(y["new_loss"])
                            == 0,
                            "protected": int(x["tp_loss"]) == 0,
                            "budget": int(x["over"]) == 0,
                        }
                        tabs["acceptance"].append(
                            dict(**panel, **gates, passed=all(gates.values()))
                        )
    roll = loadcsv(rolling / "rolling.csv")
    tabs["summary"] = list(bootstrap(roll, months))
    require(
        done == accounts.keys()
        and len(done) == 1248
        and checked == sum(map(len, fills.values()))
        and len(roll) == 21204
    )
    require(len(tabs["acceptance"]) == 120)
    dest.mkdir()
    for name, rows in tabs.items():
        export(dest / (name + ".csv"), rows)
    report = {
        "signals": sum(map(len, signals.values())),
        "accounts": len(accounts),
        "fills": checked,
        "orders": sum(map(len, journal.values())),
        "pairs": sum(map(len, changes.values())),
        "rolling": len(roll),
        "gates": len(tabs["acceptance"]),
    }
    export(dest / "audit.csv", [report])
    print(report)


if __name__ == "__main__":
    verify(*map(Path, sys.argv[1:]))
