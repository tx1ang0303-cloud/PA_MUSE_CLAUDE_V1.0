"""Independent reconstruction of execution opportunities, cash, order state and attribution."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from floor72_audit import align
from regime79_panel import panels
from retain76_audit import attribution
from scale81_size import ARMS, check
from scale81_verify import audit
from trend70_data import RECENT, START, date
from value75_more import keep
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close, orders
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
    rng = np.random.default_rng(81)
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
                    "with_add": sum(int(r["adds"]) > 0 for r in z),
                    "profitable_add": sum(float(r["add_net"]) > 1e-9 for r in z),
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


def breakdown(k, control, rows, stats):
    pool, entry, w, mode, arm = k
    for x, p in zip(control, rows, strict=True):
        require(
            x["s"] == p["s"]
            and x["start"] == p["start"]
            and x["end"] == p["end"]
            and x["m"] == p["market"]
        )
        close(float(x["net"]), float(p["prior"]))
        close(float(p["gain"]), float(p["early_net"]) + float(p["add_net"]))
    close(float(stats["fixed_scale"]), sum(float(r["add_net"]) for r in rows))
    close(float(stats["fixed_early"]), sum(float(r["early_net"]) for r in rows))
    if not arm.startswith("one"):
        close(float(stats["fixed_early"]), 0)
    for m in ("all", "stock", "crypto"):
        z = [p for p in rows if m in ("all", p["market"])]

        def total(a, k):
            return sum(float(r[k]) for r in a)

        losers = [r for r in z if float(r["prior"]) < -1e-9]
        winners = [r for r in z if float(r["prior"]) >= -1e-9]
        yield {
            "pool": pool,
            "entry_rule": entry,
            "window": w,
            "mode": mode,
            "arm": arm,
            "market": m,
            "fills": len(z),
            "prior": total(z, "prior"),
            "net": total(z, "net"),
            "gain": total(z, "gain"),
            "loss_gain": total(losers, "gain"),
            "win_gain": total(winners, "gain"),
            "hurt": sum(float(r["gain"]) < -1e-9 for r in winners),
            "saved": sum(int(r["saved"]) for r in z),
            "worse": sum(int(r["worse"]) for r in z),
            "early_net": total(z, "early_net"),
            "adds": sum(bool(int(r["add_opened"])) for r in z),
            "add_net": total(z, "add_net"),
            "back_change": total(z, "back") - total(z, "old_back"),
        }


def main(root, study, rolling, out, *, shared=False):
    check()
    if not shared:
        match(root, study, rolling)
    groups = (("drive", ARMS), ("ref", ARMS))
    if shared:
        groups = groups[:1]
    raw = loadcsv(study / "accounts.csv")
    accounts = {key(r): r for r in raw}
    trades = group(loadcsv(study / "trades.csv"))
    orders_log = group(loadcsv(study / "orders.csv"))
    months = group(loadcsv(study / "months.csv"))
    days = group(loadcsv(study / "days.csv"))
    pairs = group(loadcsv(study / "paired.csv"))
    changes = group(loadcsv(study / "changes.csv"))
    impact = {key(r): r for r in loadcsv(study / "impact.csv")}
    rolls = [] if shared else loadcsv(rolling / "rolling.csv")
    require(
        len(raw) == len(accounts) == (624 if shared else 1248)
        and len(rolls) == (0 if shared else 21204)
    )
    checked = 0
    gates = []
    episodes = []
    for sample in POOLS:
        for w, ps, _, data, specs, lo, hi, modes in panels(
            root / "raw/baseline", root / "raw/outside", root / "fresh", sample
        ):
            cache = {}
            rates = {s: dict(f) for s, (_, f) in data.items()}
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
                        require(
                            int(x["slots"]) <= 5
                            and int(x["adds"])
                            == sum(bool(int(r["add_opened"])) for r in z)
                        )
                        close(float(x["back"]), sum(float(r["back"]) for r in z))
                        close(float(x["add_net"]), sum(float(r["add_net"]) for r in z))
                        close(
                            float(x["early_net"]), sum(float(r["early_net"]) for r in z)
                        )
                        close(
                            float(x["ex3"]),
                            float(x["net"])
                            - sum(
                                sorted(
                                    [max(0.0, float(r["net"])) for r in z], reverse=True
                                )[:3]
                            ),
                        )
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
                            audit(
                                r,
                                p,
                                specs[p.s],
                                data[p.s],
                                mode,
                                kw,
                                rates[p.s],
                                cache,
                                shared,
                            )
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
                                "secured": int(x["floor_miss"]) == 0,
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
    require(
        checked == sum(map(len, trades.values()))
        and len(gates) == (60 if shared else 120)
    )
    out.mkdir()
    if not shared:
        export(
            out / "summary.csv",
            list(bootstrap(rolls, months, groups[0][1], groups[0][0])),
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
