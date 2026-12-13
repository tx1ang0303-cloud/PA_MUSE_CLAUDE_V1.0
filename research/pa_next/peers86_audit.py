"""Independent peer panels and account reconciliation against the prior comparator."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export, loadcsv
from early83_audit import bootstrap, impact
from early83_verify import baseline
from failure85_verify import verify_account
from peers86_run import panels
from peers86_signal import ARMS, check
from peers86_verify import cash, inspect, verify
from scale81_audit import group, key
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close


def main(parent, minutes, source, rolling, dest):
    check()
    baseline(parent, source, rolling)

    def read(name):
        return loadcsv(source / (name + ".csv"))

    acc = {key(r): r for r in read("accounts")}
    fills, journal, months, days = [
        group(read(name)) for name in ("trades", "orders", "months", "days")
    ]
    labels = defaultdict(list)
    for r in read("signals"):
        labels[r["pool"], r["window"]].append(r)
    printed = defaultdict(list)
    for r in read("peers"):
        printed[r["pool"], r["window"]].append(r)
    changes = defaultdict(list)
    for r in read("changes"):
        changes[key(r), r["against"]].append(r)
    dest.mkdir()
    counts = 0
    tabs = defaultdict(list)
    for pool in POOLS:
        index = None
        for w, raw, data, specs, plans, lo, hi, modes in panels(parent, minutes, pool):
            print(pool, w, flush=True)
            if w == "full" or w not in ("early", "later", "recent", "common"):
                rebuilt = inspect(plans, raw, specs, printed[pool, w])
                if w == "full":
                    primary = rebuilt
                index = rebuilt
            else:
                index = primary
            allowed = defaultdict(list)
            for p, row in zip(plans.parents, labels[pool, w], strict=True):
                for name in verify(p, row, index):
                    allowed[name].append(p)
            chosen = {arm: plans.choose(arm) for arm in ARMS}
            require(all(allowed[name] == chosen[name] for name in ARMS))
            for mode, kw in modes.items():
                refs = []
                for arm in ARMS:
                    i = pool, "drive", w, mode, arm
                    k = {
                        "pool": pool,
                        "entry_rule": "drive",
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    x = acc[i]
                    z = fills[i]
                    lookup = {(p.s, p.t): p for p in chosen[arm]}
                    require(len(lookup) == len({(p.s, p.drive) for p in chosen[arm]}))
                    verify_account(
                        x,
                        z,
                        journal[i],
                        lookup,
                        specs,
                        data,
                        mode,
                        kw,
                        hi,
                        {},
                    )
                    counts += len(z)
                    close(float(x["net"]), sum(float(r["net"]) for r in months[i]))
                    if i in days:
                        close(float(x["net"]), float(days[i][-1]["equity"]) - 500)
                    cash(x, z)
                    for against, ref, before in refs:
                        delta = impact(changes[i, against], before, z)
                        head = dict(**k, against=against)
                        close(delta["gain"], float(x["net"]) - float(ref["net"]))
                        tabs["impact"].append(dict(**head, **delta))
                        if w not in ("full", "recent") or mode not in (
                            "base",
                            "stress",
                        ):
                            continue
                        checks = {
                            "positive": float(x["net"]) > 0,
                            "diverse": float(x["exday"]) > 0,
                            "profit": delta["gain"] >= -1e-8,
                            "dd": float(x["dd"]) <= float(ref["dd"]) + 1e-8,
                            "back": float(x["back"]) <= float(ref["back"]) + 1e-8,
                            "clean": not (
                                delta["worse"] + delta["turned"] + delta["fresh"]
                            ),
                            "protected": int(x["tp_loss"]) == 0,
                            "budget": int(x["over"]) == 0,
                        }
                        tabs["acceptance"].append(
                            dict(**head, **checks, passed=all(checks.values()))
                        )
                    if arm in ("guard", "clock"):
                        refs.append((arm, x, z))
    roll = loadcsv(rolling / "rolling.csv")
    tabs["summary"] = list(bootstrap(roll, months, variants=ARMS))
    require(
        counts == sum(map(len, fills.values()))
        and len(acc) == len(ARMS) * 104
        and len(roll) == len(ARMS) * 3534
        and len(tabs["acceptance"]) == 12 * (2 * len(ARMS) - 3)
    )
    summary = {
        "observations": sum(map(len, printed.values())),
        "signals": sum(map(len, labels.values())),
        "accounts": len(acc),
        "fills": counts,
        "events": sum(map(len, journal.values())),
        "pairs": sum(map(len, changes.values())),
        "rolling": len(roll),
        "gates": len(tabs["acceptance"]),
    }
    for name, z in tabs.items():
        export(dest / (name + ".csv"), z)
    export(dest / "audit.csv", [summary])
    print(summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
