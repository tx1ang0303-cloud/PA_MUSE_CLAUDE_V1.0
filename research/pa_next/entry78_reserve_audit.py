"""Check admission timestamps and exact subset properties independently."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from compare import export, loadcsv
from entry78_audit import bootstrap, group, key
from entry78_reserve import check
from entry78_signal import ARMS
from floor72_audit import align
from verify_minute import require
from wave71_audit import close, orders


def guard_rows(directory, file):
    with (directory / (file + ".csv")).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r.get("entry_rule", "drive") == "drive" and r["arm"] == "guard":
                yield r


def match(study, roll, extra):
    for name in ("accounts", "trades", "orders", "months", "days"):
        for a, b in zip(guard_rows(study, name), guard_rows(extra, name), strict=True):
            align([a], [b])

    def k(r):
        return r["pool"], r["mode"], r["start"]

    align(
        sorted(guard_rows(roll, "rolling"), key=k),
        sorted(guard_rows(extra, "rolling"), key=k),
    )


def permits(log):
    mapping = {}
    for r in log:
        k = r["s"], int(r["decision"])
        if r["action"] == "pending":
            require(k not in mapping)
            mapping[k] = [int(r["t"])]
        elif r["action"] != "exit":
            require(len(mapping[k]) == 1)
            mapping[k].append(int(r["t"]) + int(r["action"] == "fill"))
    require(all(len(b) == 2 for b in mapping.values()))
    return mapping


def admit(row, k, clock, signals):
    s = row["s"]
    now = int(row["t"])
    arm = k[4]
    stamp = int(row["decision"])
    require(now == stamp + (900 if k[3] == "delay" else 0))
    eligible = signals.get((k[0], k[2], s, arm, stamp), [])
    require(
        any(
            clock.get((s, o), (0, 0))[0] <= now < clock.get((s, o), (0, 0))[1]
            for o in eligible
        )
    )


def audit(study, roll, extra, out):
    check()
    match(study, roll, extra)
    signals = defaultdict(list)
    for r in loadcsv(study / "signals.csv"):
        if int(r["pushes"]) < 2:
            continue
        for arm in ARMS:
            if int(r[arm]):
                signals[r["pool"], r["window"], r["s"], arm, int(r[arm])].append(
                    int(r["origin"])
                )
    accounts = {key(r): r for r in loadcsv(extra / "accounts.csv")}
    free = {key(r): r for r in loadcsv(study / "accounts.csv")}
    tr, logs, ms, ds = [
        group(loadcsv(extra / (q + ".csv")))
        for q in ("trades", "orders", "months", "days")
    ]
    effects = {key(r): r for r in loadcsv(extra / "impact.csv")}
    rolling = loadcsv(extra / "rolling.csv")
    require(len(rolling) == 21204 and len(accounts) == 552)
    gates = []
    subtotals = []
    for k, x in accounts.items():
        pool, entry, w, mode, arm = k
        require(entry == "drive")
        base = k[:-1] + ("guard",)
        reference = accounts[base]
        duration = permits(logs[base])
        orders(logs[k], len(tr[k]))
        for r in logs[k]:
            if r["action"] == "pending":
                admit(r, k, duration, signals)
        old = {(z["s"], z["origin"], z["side"]): z for z in tr[base]}
        require(len(old) == len(tr[base]))
        for z in tr[k]:
            u = old.pop((z["s"], z["origin"], z["side"]))
            require(all(z[a] == u[a] for a in z if a not in ("t", "anchor", "arm")))
        close(float(x["net"]), sum(float(z["net"]) for z in tr[k]))
        close(float(x["net"]), sum(float(z["net"]) for z in ms[k]))
        if ds[k]:
            close(float(x["net"]), float(ds[k][-1]["equity"]) - 500)
        if arm == "guard":
            continue
        y = effects[k]
        gain = float(x["net"]) - float(reference["net"])
        close(gain, float(y["gain"]))
        close(gain, -sum(float(r["net"]) for r in old.values()))
        require(int(y["added"]) == int(y["worse"]) == 0)
        change = float(x["net"]) - float(free[k]["net"])
        subtotals.append(
            {
                "pool": pool,
                "window": w,
                "mode": mode,
                "arm": arm,
                "reference": reference["net"],
                "free": free[k]["net"],
                "reserved": x["net"],
                "gain": gain,
                "change": change,
                "avoided": y["avoided"],
                "forgone": y["forgone"],
                "denied": x["denied"],
            }
        )
        if w in ("full", "recent") and mode in ("base", "stress"):
            tests = {
                "positive": float(x["net"]) > 0,
                "profit": gain >= -1e-8,
                "dd": float(x["dd"]) <= float(reference["dd"]) + 1e-8,
                "back": float(x["back"]) <= float(reference["back"]) + 1e-8,
                "worse": int(y["worse"]) == 0,
                "extra": int(y["added"]) == 0,
                "protected": int(x["tp_loss"]) == 0,
                "budget": int(x["over"]) == 0,
            }
            gates.append(
                dict(
                    pool=pool,
                    window=w,
                    mode=mode,
                    arm=arm,
                    **tests,
                    passed=all(tests.values()),
                )
            )
    require(len(gates) == 60)
    out.mkdir()
    export(out / "acceptance.csv", gates)
    export(out / "effects.csv", subtotals)
    export(out / "summary.csv", list(bootstrap(rolling, ms)))
    counts = {
        "accounts": len(accounts),
        "fills": sum(map(len, tr.values())),
        "events": sum(map(len, logs.values())),
        "rolling": len(rolling),
        "gates": len(gates),
    }
    export(out / "audit.csv", [counts])
    print(counts, flush=True)


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
