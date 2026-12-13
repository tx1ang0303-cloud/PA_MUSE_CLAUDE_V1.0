"""Independent timing audit, paired PnL and component reconciliation."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export, loadcsv
from early83_audit import bootstrap, impact
from failure85_focus import ARMS, TIMED, validate
from failure85_run import panels
from failure85_verify import verify_account
from floor72_audit import align
from scale81_audit import group, key
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close


def timing(z, name):
    signal = int(z["signal"])
    if not signal:
        return False
    start = int(z["start"])
    boundary = start + 14400 - start % 14400
    early = signal <= start + 7200
    return {
        "half": True,
        "both": early and signal < boundary,
        "elapsed": early,
        "block": signal < boundary,
        "late": not early,
    }[name]


def compare_book(head, fixed, original, current, arm):
    def index(z):
        return {(r["s"], r["t"]): r for r in z}

    old = index(original)
    new = index(current)
    require(len(old) == len(original) == len(fixed) == len(index(fixed)))
    affected = []
    for h in fixed:
        k = h["s"], h["t"]
        x = old[k]
        start = int(x["start"])
        require(start == int(h["start"]))
        for f in ("lots", "fill", "stop", "level"):
            close(float(h[f]), float(x[f]))
        close(float(h["old"]), float(x["net"]))
        close(float(h["change"]), float(h["new"]) - float(h["old"]))
        close(float(h["old_back"]), float(x["back"]))
        yes = timing(h, arm)
        if arm != "half":
            require(int(h[arm]) == int(yes))
        if yes:
            affected.append(h)
        if k not in new:
            continue
        v = new[k]
        require(
            int(v["start"]) == start
            and int(v["intervene"]) == (int(h["signal"]) if yes else 0)
        )
        scale = float(v["lots"]) / float(h["lots"])
        close(float(v["fill"]), float(h["fill"]))
        close(float(v["net"]), scale * float(h["new" if yes else "old"]))
        close(float(v["back"]), scale * float(h["new_back" if yes else "old_back"]))
        require(int(v["end"]) == int(h["new_end" if yes else "old_end"]))
    gain = sum(float(h["change"]) for h in affected)
    total = sum(float(v["net"]) for v in current) - sum(
        float(v["net"]) for v in original
    )
    return dict(
        **head,
        matched=len(old.keys() & new.keys()),
        acted=len(affected),
        effect=gain,
        portfolio=total - gain,
        better=sum(float(z["change"]) > 1e-8 for z in affected),
        hurt=sum(float(z["change"]) < -1e-8 for z in affected),
        helped=sum(max(float(z["change"]), 0) for z in affected),
        worsened=sum(min(float(z["change"]), 0) for z in affected),
        turned=sum(
            float(h["new"]) < -1e-8 and float(h["old"]) >= -1e-8 for h in affected
        ),
        reduced_back=sum(float(h["old_back"]) - float(h["new_back"]) for h in affected),
    )


def main(parent, minutes, source, rolling, timed, later, dest):
    validate()

    def read(root, t):
        return loadcsv(root / (t + ".csv"))

    def base(rows):
        return [r for r in rows if r["arm"] in ("guard", "clock", "half")]

    tables = defaultdict(list)
    acc = {key(r): r for r in read(timed, "accounts")}
    align(base(read(source, "accounts")), base(list(acc.values())))
    values = read(timed, "trades")
    align(base(read(source, "trades")), base(values))
    trades = group(values)
    logs, months, days, fixed = [
        group(read(timed, n)) for n in ("orders", "months", "days", "fixed")
    ]
    changes = defaultdict(list)
    for r in read(timed, "changes"):
        changes[key(r), r["against"]].append(r)
    n = 0
    for pool in POOLS:
        for w, _, data, specs, ideas, lo, hi, modes in panels(parent, minutes, pool):
            print(pool, w, flush=True)
            alerts = ideas.triggers("half")
            lookup = {(p.s, p.t): p for p in ideas.parents}
            for mode, kw in modes.items():
                prefix = pool, "drive", w, mode
                control = (*prefix, "clock")
                for arm in ("half", *TIMED):
                    k = (*prefix, arm)
                    z = trades[k]
                    b = acc[k]
                    head = {
                        "pool": pool,
                        "entry_rule": "drive",
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                    }
                    verify_account(
                        b,
                        [dict(row, arm="half") for row in z],
                        logs[k],
                        lookup,
                        specs,
                        data,
                        mode,
                        kw,
                        hi,
                        alerts,
                    )
                    n += len(z)
                    close(float(b["net"]), sum(float(x["net"]) for x in months[k]))
                    if days[k]:
                        close(float(b["net"]), float(days[k][-1]["equity"]) - 500)
                    pair = compare_book(head, fixed[control], trades[control], z, arm)
                    tables["paired"].append(pair)
                    for against in ("guard", "clock"):
                        idx = (*prefix, against)
                        ref = acc[idx]
                        v = impact(changes[k, against], trades[idx], z)
                        close(v["gain"], float(b["net"]) - float(ref["net"]))
                        if against == "clock":
                            close(v["gain"], pair["effect"] + pair["portfolio"])
                        tags = dict(**head, against=against)
                        tables["impact"].append(dict(**tags, **v))
                        if w not in ("full", "recent") or mode not in (
                            "base",
                            "stress",
                        ):
                            continue
                        tests = {
                            "positive": float(b["net"]) > 0,
                            "profit": v["gain"] >= -1e-8,
                            "dd": float(b["dd"]) <= float(ref["dd"]) + 1e-8,
                            "back": float(b["back"]) <= float(ref["back"]) + 1e-8,
                            "clean": not (v["fresh"] + v["worse"] + v["turned"]),
                            "protected": int(b["tp_loss"]) == 0,
                            "budget": int(b["over"]) == 0,
                        }
                        tables["acceptance"].append(
                            dict(**tags, **tests, passed=all(tests.values()))
                        )
    roll = read(later, "rolling")
    tables["summary"] = list(
        bootstrap(base(read(rolling, "rolling")) + roll, months, variants=ARMS)
    )
    require(
        len(roll) == 14136
        and len(acc) == 728
        and len(tables["paired"]) == 520
        and len(tables["acceptance"]) == 120
    )
    summary = {
        "reproduced_control_books": 312,
        "accounts": 520,
        "paired_clock": sum(map(len, fixed.values())),
        "verified_trades": n,
        "rolling": len(roll),
        "gates": 120,
    }
    tables["audit"] = [summary]
    dest.mkdir()
    for name, z in tables.items():
        export(dest / (name + ".csv"), z)
    print(summary)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
