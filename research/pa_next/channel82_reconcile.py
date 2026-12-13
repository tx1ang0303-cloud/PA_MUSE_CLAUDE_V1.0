"""Reconcile conditional fills to prints, prior orders and cash. Offline only."""

import csv
import sys
from pathlib import Path

import numpy as np

from channel82_audit import bootstrap
from channel82_wait import ARMS, confirm
from compare import export, loadcsv
from floor72_audit import align
from follow73_audit import test_phase
from regime79_panel import panels
from retain76_audit import observe
from scale81_audit import group, key
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close, ledger, orders


def baseline(main, study):
    for name in ("accounts", "trades", "orders", "days", "months"):

        def guard(folder, name=name):
            with (folder / (name + ".csv")).open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    if row["entry_rule"] == "drive" and row["arm"] == "guard":
                        yield row

        for x, y in zip(guard(main), guard(study), strict=True):
            align([x], [y])


def verify_fill(z, bars, tick, p, flag, kw):
    t, start, touch, confirm = map(
        int, [z[k] for k in ("t", "start", "touch", "confirmed")]
    )
    width = kw.get("bar", 900)
    lo = t + kw.get("delay", 0)
    d = p.side
    e = d * p.entry
    stop = d * p.stop
    route = z["arm"]
    phase = z["phase"]
    idx = bars[:, 0].searchsorted
    tape = bars[idx(lo) : idx(start) + 1]
    require(len(tape) and np.array_equal(tape[:, 0], np.arange(lo, start + 1, width)))
    tape = tape[tape[:, 5] > 0]
    high = d * tape[:, 2 if d == 1 else 3]
    low = d * tape[:, 3 if d == 1 else 2]
    require(tape[-1, 0] == start)
    selected = route == "universal" or (route != "guard" and flag)
    require(selected == (phase != "direct"))
    o = d * tape[-1, 1]
    if not selected:
        require(not touch and not confirm)
        require(all(high[:-1] < e) and all(low[:-1] > stop))
    else:
        first = int(np.flatnonzero(high >= e)[0])
        require(
            touch == tape[first, 0] and confirm == (touch // 900 + 1) * 900 <= start
        )
        require(d * (tape[first, 1] - p.entry) <= p.entry * 0.0005)
        k = int(tape[:, 0].searchsorted(confirm))
        require(min(low[:k]) > stop)
        close(float(z["test_close"]), tape[k - 1, 4])
        if d * tape[k - 1, 4] > e:
            require(phase == "limit" and route in ("held", "either", "universal"))
            boundary = e - tick + tick * 1e-7
            require(all(low[k:-1] > boundary) and low[-1] <= boundary)
            close(float(z["fill"]), p.entry)
            require(int(z["intrabar"]) == int(o > boundary))
            if o <= stop:
                require(z["tag"] == "gap_stop" and int(z["end"]) == start + width)
                close(
                    float(z["exit"]), tape[-1, 1] * (1 - d * kw.get("slip", 0) / 10000)
                )
            if int(z["intrabar"]) and int(z["tp"]) == start + width:
                require(d * tape[-1, 4] >= e + 2 * (e - stop) - 1e-8)
            return
        require(phase == "retry" and route in ("retry", "either"))
        require(all(high[k:-1] < e) and all(low[k:-1] > stop))
    require(high[-1] >= e and o > stop and o - e <= p.entry * 0.0005)
    close(float(z["fill"]), d * max(o, e))


def main(parent, primary, rolling, study, extra, dest):
    confirm()
    baseline(primary, study)

    def read(n):
        return loadcsv(study / (n + ".csv"))

    flags = {
        (r["pool"], r["window"], r["s"], int(r["t"])): r["wick"] == "True"
        or r["slow"] == "True"
        for r in loadcsv(primary / "signals.csv")
    }
    acc = {key(r): r for r in read("accounts")}
    impact = {key(r): r for r in read("impact")}
    logs, fills, months, changes, days = [
        group(read(n)) for n in ("orders", "trades", "months", "changes", "days")
    ]
    gates = []
    details = []
    checked = 0
    for pool in POOLS:
        for w, ps, _, data, specs, lo, hi, modes in panels(
            parent / "raw/baseline", parent / "raw/outside", parent / "fresh", pool
        ):
            print(pool, w, flush=True)
            plans = {(p.s, p.t): p for p in ps if keep(p, "drive") and lo <= p.t < hi}
            for mode, kw in modes.items():
                for arm in ARMS:
                    ix = pool, "drive", w, mode, arm
                    head = {
                        "pool": pool,
                        "entry_rule": "drive",
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    z = fills[ix]
                    log = logs[ix]
                    x = acc[ix]
                    require(
                        int(x["fills"]) == len(z) and int(x["candidates"]) == len(plans)
                    )
                    orders(log, len(z))
                    for r in log:
                        if r["action"] == "pending":
                            require(
                                (r["s"], int(r["decision"])) in plans
                                and int(r["t"])
                                == int(r["decision"]) + kw.get("delay", 0)
                            )
                    for r in z:
                        s = r["s"]
                        i = (s, int(r["t"]))
                        p = plans[i]
                        bars = data[s]
                        close(p.stop, float(r["stop"]))
                        close(p.entry, float(r["entry"]))
                        verify_fill(
                            r,
                            bars[0],
                            float(specs[s]["tickSz"]),
                            p,
                            flags[pool, w, *i],
                            kw,
                        )
                        ledger(r, specs[s], bars, mode)
                        test_phase(dict(r, arm="extend"), bars, mode)
                        observe(dict(r, arm="guard"), bars, mode)
                        checked += 1
                    for f in ("net", "gross", "funding", "back"):
                        close(float(x[f]), sum(float(r[f]) for r in z))
                    close(float(x["net"]), sum(float(r["net"]) for r in months[ix]))
                    if ix in days:
                        close(float(days[ix][-1]["equity"]) - 500, float(x["net"]))
                    if arm == "guard":
                        ref = x
                        old = {(r["s"], r["origin"]): r for r in z}
                        continue
                    new = {(r["s"], r["origin"]): r for r in z}
                    y = impact[ix]
                    pairs = changes[ix]
                    require(
                        len(new) == len(z)
                        and len(pairs) == len(new.keys() | old.keys())
                    )
                    close(float(x["net"]) - float(ref["net"]), float(y["gain"]))
                    close(float(y["gain"]), sum(float(r["diff"]) for r in pairs))
                    unique = set()
                    for r in pairs:
                        key0 = r["s"], r["origin"]
                        require(key0 not in unique)
                        unique.add(key0)
                        for col, g in [("old", old), ("new", new)]:
                            close(float(r[col]), float(g.get(key0, {}).get("net", 0)))
                    require(unique == new.keys() | old.keys())
                    counts = {
                        f: sum(r["phase"] == f for r in z)
                        for f in ("direct", "limit", "retry")
                    }
                    require(sum(counts.values()) == len(z))
                    removed = [
                        float(r["old"]) for r in pairs if r["group"] == "omitted"
                    ]
                    details.append(
                        dict(
                            **head,
                            **counts,
                            filtered=sum(r["action"] == "filtered" for r in log),
                            missed=sum(max(0, v) for v in removed),
                            avoided=sum(-min(0, v) for v in removed),
                            gap=sum(
                                r["tag"] == "gap_stop" and r["phase"] == "limit"
                                for r in z
                            ),
                            changed=int(y["common"]) - int(y["same_fill"]),
                        )
                    )
                    if w not in ("full", "recent") or mode not in ("base", "stress"):
                        continue
                    conditions = {
                        "positive": float(x["net"]) > 0,
                        "profit": float(y["gain"]) >= -1e-8,
                        "dd": float(x["dd"]) <= float(ref["dd"]) + 1e-8,
                        "back": float(x["back"]) <= float(ref["back"]) + 1e-8,
                        "no_worse": not any(
                            float(r["new"]) < min(0, float(r["old"])) - 1e-8
                            for r in pairs
                        ),
                        "protected": int(x["tp_loss"]) == 0,
                        "budget": int(x["over"]) == 0,
                    }
                    gates.append(
                        dict(**head, **conditions, passed=all(conditions.values()))
                    )
    added = loadcsv(extra / "rolling.csv")
    rolls = [r for r in loadcsv(rolling / "rolling.csv") if r["arm"] == "guard"] + added
    summary = list(bootstrap(rolls, months, ("guard", "held")))
    require(
        len(gates) == 48
        and checked == sum(map(len, fills.values()))
        and len(acc) == 520
        and len(added) == 3534
    )
    report = {
        "accounts": len(acc),
        "fills": checked,
        "events": sum(map(len, logs.values())),
        "pairs": sum(map(len, changes.values())),
        "rolling": len(added),
        "gates": len(gates),
    }
    dest.mkdir()
    for name, rs in [
        ("audit", [report]),
        ("acceptance", gates),
        ("phases", details),
        ("summary", summary),
    ]:
        export(dest / (name + ".csv"), rs)
    print(report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
