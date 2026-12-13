"""Second review: reconcile incremental action clocks, open fills and account changes."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export, loadcsv
from early83_audit import bootstrap, impact, stages
from early83_defense import EXTRA, validate
from early83_run import compare, panels
from early83_signal import choose
from early83_verify import verify_account
from floor72_audit import align
from scale81_audit import group, key
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close


def actions(r, data, rates, kw):
    failure, request, default = map(
        int, (r["failure_at"], r["defend_at"], r["default_cut"])
    )
    if not failure:
        require(not (request or default))
        return
    s = r["s"]
    a = data[s][0]
    start = int(r["start"])
    w = kw.get("bar", 900)
    e, level, stop = map(float, (r["fill"], r["level"], r["stop"]))
    d = int(r["side"])
    require(
        failure == int(r["t"]) + (4 - int(r["hours"])) * 3600
        and r["finish4"] == "failed"
    )
    require(start < failure < int(r["end"]))

    def underwater(t):
        j = a[:, 0].searchsorted(start)
        i = a[:, 0].searchsorted(t)
        require(a[i - 1, 0] == t - w and a[i - 1, 5] > 0)
        c = a[i - 1, 4]
        fee = kw.get("fee", 14) * 0.0001
        carry = 0
        last = e
        k = j
        for ts in range(start, t, w):
            if ts > start:
                carry += d * last * rates[s].get(ts, 0)
            if k < i and a[k, 0] == ts:
                if a[k, 5] > 0:
                    last = a[k, 4]
                k += 1
        require(d * (c - level) <= 0 and d * (c - e) - fee * (e + c) - carry < 0)
        require(all(not int(r[f]) or int(r[f]) > t for f in ("part", "be", "tp")))
        return c

    c = underwater(failure)
    require(default == int(d * (c - e) <= -0.5 * d * (e - stop)))
    if not request:
        require(default or r["arm"] == "second")
        return
    require(not default or r["arm"] == "all")
    second = r["arm"] == "second"
    require(request == failure + 900 * second)
    if second:
        underwater(request)
        seq = a[a[:, 0].searchsorted(failure) : a[:, 0].searchsorted(request)]
        require(len(seq) * w == 900 and min(seq[:, 5]) > 0)
    i = a[:, 0].searchsorted(request)
    while i < len(a) and a[i, 5] <= 0:
        i += 1
    t, o = a[i, :2]
    x = o * (1 - d * kw.get("slip", 0) * 0.0001)
    if d * (o - stop) <= 0 or r["arm"] == "all":
        require(
            r["tag"] == ("gap_stop" if d * (o - stop) <= 0 else "crossed")
            and int(r["end"]) == t + w
            and not r["trim"]
        )
        close(float(r["exit"]), x)
    else:
        require(r["trim"] == "defense" and int(r["part"]) == t + w)
        close(float(r["partial"]), x)


def typed(z):
    return [
        {
            "s": r["s"],
            "m": r["m"],
            "side": int(r["side"]),
            "drive": int(r["drive"]),
            "t": int(r["t"]),
            "net": float(r["net"]),
            "lots": float(r["lots"]),
        }
        for r in z
    ]


def main(parent, minutes, source, rolling, defense, later, dest):
    validate()

    def read(folder, name):
        return loadcsv(folder / (name + ".csv"))

    def refs(z):
        return [r for r in z if r["arm"] in ("guard", "clock", "burst")]

    def mirror(name):
        old = refs(read(source, name))
        new = read(defense, name)
        align(
            [r for r in old if r["arm"] == "burst"],
            [r for r in new if r["arm"] == "burst"],
        )
        return [r for r in old if r["arm"] != "burst"] + new

    align(read(source, "signals"), read(defense, "signals"))
    acc = {key(r): r for r in mirror("accounts")}
    trades, months, days, log = [
        group(mirror(name)) for name in ("trades", "months", "days", "orders")
    ]
    changes = group(read(defense, "changes"))
    tab = defaultdict(list)
    checked = 0
    for pool in POOLS:
        for w, raw, data, specs, plans, lo, hi, modes in panels(parent, minutes, pool):
            print(pool, w, flush=True)
            lookup = {(p.s, p.t): p for p in choose(plans, "burst")}
            rates = {s: dict(f) for s, (_, f) in data.items()}
            for mode, kw in modes.items():
                for arm in EXTRA:
                    k = pool, "drive", w, mode, arm
                    fields = {
                        "pool": pool,
                        "entry_rule": "drive",
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    x, z = acc[k], trades[k]
                    verify_account(x, z, log[k], lookup, specs, data, mode, kw, hi)
                    close(float(x["net"]), sum(float(v["net"]) for v in months[k]))
                    if days[k]:
                        close(float(x["net"]), float(days[k][-1]["equity"]) - 500)
                    for r in z:
                        actions(r, data, rates, kw)
                    checked += len(z)
                    outcomes = list(stages(z, raw, hi))
                    close(
                        float(x["failed_net"]),
                        sum(r["net"] for r in outcomes if r["outcome"] == "failed"),
                    )
                    for against in ("burst", "guard", "clock"):
                        idx = (*k[:-1], against)
                        before = trades[idx]
                        ref = acc[idx]
                        ch = [
                            {f: str(v) for f, v in p.items()}
                            for p in compare(typed(before), typed(z))
                        ]
                        if against == "burst":
                            align(ch, changes[k])
                            prev = {
                                (r["s"], r["drive"], r["side"]): float(r["net"])
                                for r in before
                            }
                            selected = [r for r in z if int(r["defend_at"])]
                            common = [
                                (
                                    prev.get((r["s"], r["drive"], r["side"])),
                                    float(r["net"]),
                                )
                                for r in selected
                            ]
                            delta = [b - a for a, b in common if a is not None]
                            tab["actions"].append(
                                dict(
                                    **fields,
                                    failures=sum(int(r["failure_at"]) > 0 for r in z),
                                    requests=len(selected),
                                    matched=len(delta),
                                    helped=sum(v > 1e-8 for v in delta),
                                    hurt=sum(v < -1e-8 for v in delta),
                                    saved=sum(
                                        a < 0 <= b for a, b in common if a is not None
                                    ),
                                    flipped=sum(
                                        b < 0 <= a for a, b in common if a is not None
                                    ),
                                    change=sum(delta),
                                    better=sum(max(v, 0) for v in delta),
                                    worse=sum(min(v, 0) for v in delta),
                                )
                            )
                        delta = impact(ch, before, z)
                        close(delta["gain"], float(x["net"]) - float(ref["net"]))
                        head = dict(**fields, against=against)
                        tab["impact"].append(dict(**head, **delta))
                        if w not in ("full", "recent") or mode not in (
                            "base",
                            "stress",
                        ):
                            continue
                        checks = {
                            "positive": float(x["net"]) > 0,
                            "profit": delta["gain"] >= -1e-8,
                            "dd": float(x["dd"]) <= float(ref["dd"]) + 1e-8,
                            "back": float(x["back"]) <= float(ref["back"]) + 1e-8,
                            "clean": not (
                                delta["worse"] + delta["turned"] + delta["fresh"]
                            ),
                            "protected": int(x["tp_loss"]) == 0,
                            "budget": int(x["over"]) == 0,
                        }
                        tab["acceptance"].append(
                            dict(**head, **checks, passed=all(checks.values()))
                        )
    roll = read(later, "rolling")
    tab["summary"] = list(
        bootstrap(
            refs(read(rolling, "rolling")) + roll,
            months,
            variants=("guard", "clock", "burst", "half", "all"),
        )
    )
    require(
        len(tab["actions"]) == 312
        and len(roll) == 7068
        and len(tab["acceptance"]) == 108
    )
    summary = {
        "matched_burst": 104,
        "accounts": len(tab["actions"]),
        "trades": checked,
        "requests": sum(r["requests"] for r in tab["actions"]),
        "gates": len(tab["acceptance"]),
        "rolling": len(roll),
    }
    tab["audit"].append(summary)
    dest.mkdir()
    for name, z in tab.items():
        export(dest / (name + ".csv"), z)
    print(summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
