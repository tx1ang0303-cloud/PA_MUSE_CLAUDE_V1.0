"""Independent reconstruction of input screens, cash, order state and attribution."""

import sys
from collections import defaultdict
from math import ceil, floor
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_audit import align
from follow73_audit import test_phase
from trend70_data import RECENT, START, date
from value75_more import ARMS, check, keep
from value75_panel import POOLS
from value75_run import batches
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_rank import DAY, FOUR


def independent(p, a, tick):
    # A literal chronological replay on a truncated frame. Ignore all later prints.
    pos = a[:, 0].searchsorted(p.t)
    rows = a[pos - 1936 : pos]
    require(
        len(rows) == 1936
        and rows[0, 0] == p.t - 121 * FOUR
        and rows[-1, 0] + 900 == p.t
        and np.all(np.diff(rows[:, 0]) == 900)
    )
    d = p.side
    peaks, troughs = [], []
    for b in rows.reshape(121, 16, 6):
        r = b[b[:, 5] > 0]
        if not len(r):
            r = b[:1]
        peaks.append(max(r[:, 2]) if d > 0 else -min(r[:, 3]))
        troughs.append(min(r[:, 3]) if d > 0 else -max(r[:, 2]))
    top = max(peaks[-19:-1])
    low = min(troughs[-19:-1])
    close(top, d * p.level)
    e = d * p.entry
    require(e >= peaks[-1] and d * rows[-1, 4] > top)
    objectives = [top + (top - low), e + 2 * abs(p.stop - p.entry)]
    for j in range(2, 102):
        if peaks[j] > max(e, peaks[j - 2], peaks[j - 1], *peaks[j + 1 :]):
            objectives.append(peaks[j])
    t = d * min(objectives) / tick
    target = round(max(1, floor(t + 1e-7) if d > 0 else ceil(t - 1e-7)) * tick, 12)
    close(p.unit_target, target)
    adjusted = p.entry * (1 + d / 2000)
    stop = p.stop * (1 - d / 2000)
    f = (10000 + d * 19) / 10000
    g = (10000 - d * 19) / 10000
    income = d * (target * g - adjusted * f)
    cost = d * (adjusted * f - stop * g)
    close(income, p.net_room)
    close(cost, p.planned_loss)
    require((income + 1e-12 >= cost) == p.space or abs(income - cost) < 1e-11)
    start = max(j for j in range(102, 120) if troughs[j] == low)
    n = 0
    for j in range(start + 1, 119):
        if (
            j >= 104
            and peaks[j] > max(peaks[j - 2], peaks[j - 1], peaks[j + 1], peaks[j + 2])
            and all(peaks[j] > v for v in peaks[start:j])
        ):
            n += 1
    require(n == p.pushes and p.wave == (n < 2))
    clear = (
        all(r[5] > 0 and d * r[4] > top for r in rows[-2:])
        and d * rows[-1, 4] - top >= p.entry * 0.0043
    )
    require(p.firm == bool(clear) and p.both == (p.firm and p.space))


def key(r):
    return tuple(r[k] for k in ("pool", "window", "mode", "arm"))


def group(rows):
    result = defaultdict(list)
    for row in rows:
        result[key(row)].append(row)
    return result


def match(root, study, roll):
    for folder, filename in [(study, "accounts"), (study, "trades"), (roll, "rolling")]:
        file = filename + ".csv"
        ref = [
            r
            for r in loadcsv(
                root / ("rolling" if filename == "rolling" else "study") / file
            )
            if r["arm"] == "ref"
        ]
        fresh = [
            r
            for r in loadcsv(folder / file)
            if r["pool"] == "original" and r["arm"] == "ref"
        ]
        align(ref, fresh)


def bootstrap(roll, months):
    rng = np.random.default_rng(75)
    ii = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, -1
    )[:, :22]
    expect = [date(s) for s in range(START, RECENT + 1, DAY)]
    for sample in POOLS:
        for mode in ("base", "stress"):
            for arm in ARMS:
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
                series = months[sample, "full", mode, arm]
                require(
                    len(series) == 23
                    and series[0]["month"] == "2025-02"
                    and series[-1]["month"] == "2026-12"
                )
                m = np.array([float(r["net"]) for r in series[:-1]])
                money = m[ii].sum(axis=1)
                if arm == "ref":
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


def main(root, additional, study, rolling, out):
    check()
    match(root, study, rolling)
    raw = loadcsv(study / "accounts.csv")
    accounts = {key(r): r for r in raw}
    trades = group(loadcsv(study / "trades.csv"))
    orders_log = group(loadcsv(study / "orders.csv"))
    months = group(loadcsv(study / "months.csv"))
    days = group(loadcsv(study / "days.csv"))
    pairs = group(loadcsv(study / "pairs.csv"))
    impact = {key(r): r for r in loadcsv(study / "impact.csv")}
    rolls = loadcsv(rolling / "rolling.csv")
    ideas = loadcsv(study / "ideas.csv")
    stored = {(r["pool"], r["window"], r["s"], int(r["t"])): r for r in ideas}
    require(
        len(stored) == len(ideas)
        and len(raw) == len(accounts) == 644
        and len(rolls) == 24738
    )
    tested = checked = 0
    gates = []
    for sample in POOLS:
        for w, ps, data, specs, lo, hi, modes in batches(root, additional, sample):
            if w not in ("early", "later", "recent", "common"):
                for p in ps:
                    independent(p, data[p.s][0], float(specs[p.s]["tickSz"]))
                    row = stored[sample, w, p.s, p.t]
                    for k in ("space", "firm", "wave", "both"):
                        require(row[k] == str(p.keep(k)))
                    require(keep(p, "drive") == bool(p.pushes >= 2))
                    require(keep(p, "split") == bool(p.pushes >= 2 or p.m == "stock"))
                    tested += 1
            plans = {(p.s, p.t): p for p in ps}
            for mode, kw in modes.items():
                for arm in ARMS:
                    k = sample, w, mode, arm
                    x = accounts[k]
                    z = trades[k]
                    journal = orders_log[k]
                    orders(journal, len(z))
                    for event in journal:
                        if event["action"] == "pending":
                            q = plans[event["s"], int(event["decision"])]
                            require(
                                keep(q, arm)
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
                            keep(p, arm)
                            and lo <= p.t
                            and p.t + kw.get("delay", 0) <= int(r["start"])
                            and int(r["end"]) <= hi
                        )
                        close(float(r["entry"]), p.entry)
                        close(float(r["stop"]), p.stop)
                        ledger(r, specs[p.s], data[p.s], mode)
                        test_phase(dict(r, arm="extend"), data[p.s], mode)
                        checked += 1
                    if arm == "ref":
                        original = x
                        old = z
                        continue
                    y = impact[k]
                    group1 = pairs[k]
                    require(
                        int(y["common"]) + int(y["omitted"]) == len(old)
                        and int(y["common"]) + int(y["added"]) == len(z)
                    )
                    require(int(y["common"]) == int(y["same_fill"]))
                    pnl = [
                        float(r["net"])
                        for r in old
                        if not keep(plans[r["s"], int(r["t"])], arm)
                    ]
                    require(len(pnl) == int(y["filtered"]))
                    close(float(y["avoided"]), -sum(n for n in pnl if n < 0))
                    close(float(y["forgone"]), sum(n for n in pnl if n > 0))
                    close(float(y["gain"]), float(x["net"]) - float(original["net"]))
                    close(
                        float(y["gain"]),
                        sum(float(r["new"]) - float(r["old"]) for r in group1),
                    )
                    close(float(y["gain"]), float(y["other"]) - sum(pnl))
                    require(
                        int(y["new_loss"])
                        == sum(
                            r["group"] == "added" and float(r["new"]) < -1e-8
                            for r in group1
                        )
                    )
                    if w in ("full", "recent") and mode in ("base", "stress"):
                        tests = {
                            "positive": float(x["net"]) > 0,
                            "profit": float(y["gain"]) >= -1e-8,
                            "dd": float(x["dd"]) <= float(original["dd"]) + 1e-8,
                            "back": float(x["back"]) <= float(original["back"]) + 1e-8,
                            "worse": int(y["worse"]) == 0,
                            "extra": int(y["new_loss"]) == 0,
                            "protected": int(x["tp_loss"]) == 0,
                            "budget": int(x["over"]) == 0,
                        }
                        gates.append(
                            dict(
                                pool=sample,
                                window=w,
                                mode=mode,
                                arm=arm,
                                **tests,
                                passed=all(tests.values()),
                            )
                        )
    require(
        tested == len(ideas)
        and checked == sum(map(len, trades.values()))
        and len(gates) == 72
    )
    out.mkdir()
    export(out / "summary.csv", list(bootstrap(rolls, months)))
    export(out / "acceptance.csv", gates)
    counts = {
        "signals": tested,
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
