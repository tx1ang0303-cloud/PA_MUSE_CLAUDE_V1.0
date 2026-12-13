"""Second review of opportunity costs, coexisting risk and entry-day concentration."""

import sys
from collections import defaultdict
from pathlib import Path

from cluster89_engine import ARMS as ALL
from cluster89_engine import CONTROL, check
from cluster89_engine import source as origin
from compare import export
from early83_audit import bootstrap, impact
from peers86_reconcile import audit_roll
from scale81_audit import group, key
from swing87_results import assess, read
from trend70_data import RECENT, date
from triangle88_results import markets
from verify_minute import require
from wave71_audit import close


def cohorts(z, h):
    groups = defaultdict(list)
    for v in z:
        groups[date(int(v["start"]))].append(v)
    for day, seq in sorted(groups.items()):
        starts = sorted({int(r["start"]) for r in seq})
        portfolio = [
            [r for r in z if int(r["start"]) <= t < int(r["end"])] for t in starts
        ]
        yield dict(
            **h,
            day=day,
            fills=len(seq),
            net=sum(float(r["net"]) for r in seq),
            back=sum(float(r["back"]) for r in seq),
            peak=max(len(p) for p in portfolio),
            gross_risk=max(sum(float(r["risk"]) for r in p) for p in portfolio),
            losses=sum(float(r["net"]) < 0 for r in seq),
            stock=sum(r["m"] == "stock" for r in seq),
            s=" ".join(r["s"] for r in seq),
        )


def differences(v, a, b):
    res = impact(v, a, b)
    removed = [r for r in v if r["match"] == "omitted"]
    new = [r for r in v if r["match"] == "added"]
    saved = sum(max(-float(r["old"]), 0) for r in removed)
    missed = sum(max(float(r["old"]), 0) for r in removed)
    close(res["omitted"], saved - missed)
    return dict(
        **res, saved=saved, missed=missed, excluded=len(removed), substitute=len(new)
    )


def main(folder, rolling, review, dest):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    rows = read(folder, "accounts")
    accounts = {key(x): x for x in rows}
    require(len(accounts) == len(rows) == 124 * len(ALL))
    fills = group(read(folder, "trades"))
    changes = defaultdict(list)
    for r in read(folder, "changes"):
        changes[key(r), r["against"]].append(r)
    months = group(read(folder, "months"))
    for i, x in accounts.items():
        close(float(x["net"]), sum(float(r["net"]) for r in months[i]))
        pool, entry, w, mode, arm = i
        z = fills[i]
        head = {
            "pool": pool,
            "entry_rule": entry,
            "window": w,
            "mode": mode,
            "arm": arm,
        }
        require(len(z) == int(x["fills"]))
        if w in ("full", "recent", "common"):
            ms = list(markets(z, head))
            for v in ms:
                if v["segment"] == "all":
                    close(v["net"], float(x[v["market"] + "_net"]))
            tabs["markets"].extend(ms)
        for r in z:
            require(
                0 < float(r["risk"]) <= 1.25 + 1e-7
                and float(r["side"]) * (float(r["fill"]) - float(r["stop"])) > 0
            )
            if int(r["be"]) and float(r["net"]) < -1e-8:
                tabs["breach"].append(r)
        close(sum(float(r["net"]) for r in z), float(x["net"]))
        for stage in ("below", "reached", "partial"):
            chosen = [
                r
                for r in z
                if stage
                == (
                    "partial"
                    if int(r["tp"])
                    else "reached"
                    if int(r["be"])
                    else "below"
                )
            ]
            tabs["stages"].append(
                dict(
                    **head,
                    stage=stage,
                    fills=len(chosen),
                    net=sum(float(r["net"]) for r in chosen),
                    back=sum(float(r["back"]) for r in chosen),
                    losses=sum(float(r["net"]) < -1e-8 for r in chosen),
                )
            )

        daily = list(cohorts(z, head))
        ordered = sorted(daily, key=lambda r: (-r["net"], r["day"]))
        require(len(ordered) == int(x["entry_days"]) and int(x["slots"]) <= 5)
        close(float(x["ex2"]), sum(r["net"] for r in ordered[2:]))
        close(float(x["ex5"]), sum(r["net"] for r in ordered[5:]))
        close(float(x["worst_day"]), min((r["net"] for r in daily), default=0.0))
        require(not daily or max(r["peak"] for r in daily) <= int(x["slots"]))
        tabs["cohorts"].extend(daily)
        top = {r["day"] for r in ordered[:2]}
        for tag, seg in (
            ("single", [r for r in daily if r["fills"] == 1]),
            ("multiple", [r for r in daily if r["fills"] > 1]),
            ("rest", [r for r in daily if r["day"] not in top]),
        ):
            tabs["dates"].append(
                dict(
                    **head,
                    tag=tag,
                    days=len(seg),
                    fills=sum(v["fills"] for v in seg),
                    positive=sum(v["net"] > 1e-8 for v in seg),
                    net=sum(v["net"] for v in seg),
                    worst=min((v["net"] for v in seg), default=0.0),
                )
            )
        if arm in CONTROL:
            continue
        for against in dict.fromkeys(("guard", "clock", origin(arm))):
            base = (*i[:-1], against)
            out = differences(changes.pop((i, against), []), fills[base], z)
            close(out["gain"], float(x["net"]) - float(accounts[base]["net"]))
            tabs["impact"].append(dict(**head, against=against, **out))
            if w in ("recent", "full") and mode in ("base", "stress"):
                passed = assess(x, accounts[base], z, fills[base])
                prior = passed.pop("passed")
                ex2 = float(x["ex2"]) > 1e-8
                safe = int(x["be_loss"]) == 0
                tabs["acceptance"].append(
                    dict(
                        **head,
                        against=against,
                        **passed,
                        previous=prior,
                        ex2=ex2,
                        safe=safe,
                        passed=prior and ex2 and safe,
                    )
                )
    require(not changes)
    series = read(rolling, "rolling")
    tabs["summary"] = list(bootstrap(series, months, variants=ALL))
    tabs["windows"] = list(audit_roll(series, tabs["summary"]))
    require(len(series) == 3534 * len(ALL))
    for r in series:
        if r["start"] == date(RECENT):
            account = accounts[r["pool"], "drive", "recent", r["mode"], r["arm"]]
            for k in r.keys() & account.keys():
                require(r[k] == account[k])

    for win in tabs["windows"]:
        g = [r for r in series if all(r[k] == win[k] for k in ("pool", "arm", "mode"))]
        win.update(
            positive_ex2=sum(min(float(r["net"]), float(r["ex2"])) > 1e-8 for r in g),
            positive_ex5=sum(min(float(r["net"]), float(r["ex5"])) > 1e-8 for r in g),
            reserve=max(float(r["peak_reserve"]) for r in g),
            group_risk=max(float(r["peak_group"]) for r in g),
        )
    for mode in ("base", "stress"):
        for arm in ALL:
            batch = [
                r
                for i, r in accounts.items()
                if i[0] == "paired" and i[3:] == (mode, arm)
            ]
            require(len(batch) == 10)
            tabs["history"].append(
                {
                    "mode": mode,
                    "arm": arm,
                    "fills": sum(int(r["fills"]) for r in batch),
                    "positive": sum(float(r["net"]) > 1e-8 for r in batch),
                    "net": sum(float(r["net"]) for r in batch),
                    "back": sum(float(r["back"]) for r in batch),
                    "dd": max(float(r["dd"]) for r in batch),
                    "be_loss": sum(int(r["be_loss"]) for r in batch),
                }
            )

    audits = read(review, "review")
    require(len(audits) == len(rows) and len(tabs["acceptance"]) == 12 * 32)
    for r in audits:
        x = accounts[r["pool"], "drive", r["window"], r["mode"], r["arm"]]
        require(x["fills"] == r["fills"] and x["scaled"] == r["scaled"])
    report = dict(
        accounts=len(rows),
        trades=sum(map(len, fills.values())),
        rolling=len(series),
        **{k: len(v) for k, v in tabs.items()},
    )
    tabs["audit"] = [report]
    for k, r in tabs.items():
        export(dest / (k + ".csv"), r)
    print(report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
