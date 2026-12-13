"""Reconcile filter opportunity costs, cash, side and concentration separately."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from compare import export, loadcsv
from peers86_signal import ARMS, admit, check
from peers86_verify import cash
from scale81_audit import group, key
from trend70_data import day
from verify_minute import require
from wave71_audit import close
from wave71_rank import DAY


def fixed(dst, k, old, current, eligible, delta):
    fixed = [v for v in old if (v["s"], v["t"]) not in eligible]
    net = [float(v["net"]) for v in fixed]
    avoided = -sum(min(0, v) for v in net)
    missed = sum(max(0, v) for v in net)
    after = {(r["s"], r["t"]): r for r in current}
    require(set(after) <= eligible and len(current) == len(after))
    before = {(r["s"], r["t"]): r for r in old}
    require(len(old) == len(before))
    blocked = set(before) - eligible
    displaced = set(before) - set(after) - blocked
    added = set(after) - set(before)
    effect = 0.0
    for i in before.keys() & after.keys():
        x, y = before[i], after[i]
        require(all(x[f] == y[f] for f in ("start", "fill", "side", "stop")))
    for x in old:
        z = after.get((x["s"], x["t"]))
        if z:
            effect += float(z["net"]) - float(x["net"])
    reallocation = (
        effect
        + sum(float(z["net"]) for z in current if (z["s"], z["t"]) in added)
        - sum(float(z["net"]) for z in old if (z["s"], z["t"]) in displaced)
    )
    close(avoided - missed + reallocation, delta)
    dst.append(
        {
            **k,
            "dropped": len(net),
            "avoided": avoided,
            "missed": missed,
            "fixed": avoided - missed,
            "displaced": len(displaced),
            "added": len(added),
            "portfolio": reallocation,
            "change": delta,
            "single": effect,
        }
    )


def audit_roll(rows, summary):
    grouped = defaultdict(list)
    for r in rows:
        net = float(r["net"])
        close(net, float(r["best_value"]) + float(r["exday"]))
        close(net, float(r["long_net"]) + float(r["short_net"]))
        require(int(r["slots"]) <= 5 and int(r["long_count"]) <= int(r["fills"]))
        require(day(r["last"]) - day(r["start"]) == 90 * DAY)
        if int(r["fills"]):
            require(
                r["start"] <= r["best_date"] <= r["last"] and int(r["entry_days"]) > 0
            )
        else:
            require(not r["best_date"] and net == 0)
        grouped[r["pool"], r["mode"], r["arm"]].append(r)
    for q in summary:
        group = grouped[q["pool"], q["mode"], q["arm"]]
        require(
            sum(float(r["net"]) > 0 for r in group) == int(q["positive"])
            and len(group) == 589
        )
        wins = sum(min(float(r["net"]), float(r["exday"])) > 1e-8 for r in group)
        yield {
            "pool": q["pool"],
            "mode": q["mode"],
            "arm": q["arm"],
            "positive": q["positive"],
            "positive_exday": wins,
            "empty": sum(int(r["fills"]) == 0 for r in group),
            "median_exday": median(float(r["exday"]) for r in group),
            "worst_exday": min(float(r["exday"]) for r in group),
        }


def main(source, rolling, review, transfer, dest):
    check()
    dest.mkdir()
    d = defaultdict(list)
    observations = loadcsv(source / "signals.csv")
    cohorts = defaultdict(dict)
    for p in observations:
        p["own_n"] = int(p["own_n"])
        p["own_held"] = int(p["own_held"])
        cohorts[p["pool"], p["window"]][p["s"], p["t"]] = p
    require(sum(map(len, cohorts.values())) == len(observations))
    trades = group(loadcsv(source / "trades.csv"))
    accounts = {key(a): a for a in loadcsv(source / "accounts.csv")}
    pairs = {(key(x), x["against"]): x for x in loadcsv(review / "impact.csv")}
    for idx, r in accounts.items():
        k = dict(zip(("pool", "entry_rule", "window", "mode", "arm"), idx, strict=True))
        p, _entry, w, _m, arm = idx
        z = trades[idx]
        view = cohorts[p, w]
        allowed = {i for i, f in view.items() if admit(f, arm)}
        require(len(z) == int(r["fills"]) and len(allowed) == int(r["candidates"]))
        close(
            sum(float(t["gross"]) - float(t["fees"]) - float(t["funding"]) for t in z),
            float(r["net"]),
        )
        close(float(r["net"]), float(r["stock_net"]) + float(r["crypto_net"]))
        if arm == "clock":
            for category in ("failed", "mixed", "follow", "sparse"):
                for side in ("1", "-1"):
                    q = [
                        t
                        for t in z
                        if t["side"] == side and view[t["s"], t["t"]]["own"] == category
                    ]
                    d["groups"].append(
                        {
                            **k,
                            "category": category,
                            "side": side,
                            "fills": len(q),
                            "net": sum(float(t["net"]) for t in q),
                            "back": sum(float(t["back"]) for t in q),
                        }
                    )
        elif arm != "guard":
            before = idx[:-1] + ("clock",)
            change = float(r["net"]) - float(accounts[before]["net"])
            close(change, float(pairs[idx, "clock"]["gain"]))
            fixed(d["fixed"], k, trades[before], z, allowed, change)
    d["windows"] = list(
        audit_roll(loadcsv(rolling / "rolling.csv"), loadcsv(review / "summary.csv"))
    )
    cross = loadcsv(transfer / "accounts.csv")
    frames = defaultdict(list)
    for r in loadcsv(transfer / "trades.csv"):
        frames[key(r), r["panel"]].append(r)
    old = defaultdict(list)
    count = 0
    for r in cross:
        ts = frames[key(r), r["panel"]]
        require(len(ts) == int(r["fills"]) and int(r["slots"]) <= 5)
        count += len(ts)
        close(sum(float(h["net"]) for h in ts), float(r["net"]))
        cash(r, ts)
        if r["window"] not in ("full", "recent"):
            old[r["panel"], r["mode"], r["arm"]].append(r)
    for (panel, mode, arm), grouped in old.items():
        require(len(grouped) == 10)
        d["historical"].append(
            {
                "panel": panel,
                "mode": mode,
                "arm": arm,
                "positive": sum(float(x["net"]) > 1e-8 for x in grouped),
                "fills": sum(int(x["fills"]) for x in grouped),
                "net": sum(float(x["net"]) for x in grouped),
                "days": sum(
                    (day(x["last_date"]) - day(x["start_date"])) // DAY + 1
                    for x in grouped
                ),
                "max_dd": max(float(x["dd"]) for x in grouped),
                "back": sum(float(x["back"]) for x in grouped),
            }
        )
    joint = [r for r in loadcsv(transfer / "signals.csv") if r["pool"] == "joint"]
    for w in ("full", "recent"):
        meta = {(r["s"], r["t"]): r for r in joint if r["window"] == w}
        for mode in ("base", "stress"):
            z = trades["joint", "drive", w, mode, "clock"]
            for n in range(3):
                q = []
                for r in z:
                    rec = meta[r["s"], r["t"]]
                    if sum(rec[k] == "failed" for k in ("own", "local")) == n:
                        q.append(r)
                d["replication"].append(
                    {
                        "window": w,
                        "mode": mode,
                        "agree": n,
                        "fills": len(q),
                        "net": sum(float(t["net"]) for t in q),
                    }
                )
    require(
        len(cross) == 26 * 2 * len(ARMS)
        and len(d["fixed"]) == 104 * (len(ARMS) - 2)
        and len(d["windows"]) == 6 * len(ARMS)
        and sum(map(len, frames.values())) == count
    )
    out = {
        "accounts": len(cross),
        "trades": count,
        "main_fills": sum(map(len, trades.values())),
        **{k: len(v) for k, v in d.items()},
    }
    d["audit"] = [out]
    for name, records in d.items():
        export(dest / (name + ".csv"), records)
    print(out)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
