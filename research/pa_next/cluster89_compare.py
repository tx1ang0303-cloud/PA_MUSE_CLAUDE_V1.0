"""Exploratory common controls, match every trade and compare across books."""

import sys
from collections import defaultdict
from pathlib import Path

from cluster89_engine import CONTROL
from cluster89_post import ARMS, check
from cluster89_results import cohorts, differences
from compare import export
from early83_audit import bootstrap
from early83_run import compare
from peers86_reconcile import audit_roll
from scale81_audit import group, key
from swing87_more import strings
from swing87_results import assess, read
from trend70_data import RECENT, date
from triangle88_results import markets
from verify_minute import require
from wave71_audit import close


def typed(rows):
    return [
        {
            **r,
            "net": float(r["net"]),
            "lots": float(r["lots"]),
            "drive": int(r["drive"]),
            "side": int(r["side"]),
            "t": int(r["t"]),
        }
        for r in rows
    ]


def main(folder, extra, rolling, later, review, dest):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    rows = read(extra, "accounts")
    accounts = {key(r): r for r in rows}
    require(len(rows) == len(accounts) == 124 * len(ARMS))
    audits = read(review, "review")
    require(len(audits) == len(rows))
    for r in audits:
        v = accounts[r["pool"], "drive", r["window"], r["mode"], r["arm"]]
        require(v["fills"] == r["fills"] and r["scaled"] == v["scaled"])
    require(read(folder, "signals") == read(extra, "signals"))

    def prior(name):
        return [r for r in read(folder, name) if r["arm"] in CONTROL]

    orig = {key(r): r for r in prior("accounts")}
    base = group(prior("trades"))
    fills = group(read(extra, "trades"))
    months = group(read(extra, "months") + prior("months"))
    for i, r in accounts.items():
        z = fills[i]
        header = {k: r[k] for k in ("pool", "entry_rule", "window", "mode", "arm")}
        close(float(r["net"]), sum(float(x["net"]) for x in z))
        close(float(r["net"]), sum(float(x["net"]) for x in months[i]))
        daily = list(cohorts(z, header))
        close(float(r["ex2"]), sum(sorted([v["net"] for v in daily])[:-2]))
        tabs["cohorts"].extend(daily)
        if r["window"] in ("full", "recent", "common"):
            tabs["markets"].extend(markets(z, header))
        for against in CONTROL:
            j = (*i[:-1], against)
            change = [strings(x) for x in compare(typed(base[j]), typed(z))]
            output = differences(change, base[j], z)
            close(output["gain"], float(r["net"]) - float(orig[j]["net"]))
            tabs["impact"].append(dict(**header, against=against, **output))
            if r["window"] in ("recent", "full") and r["mode"] in ("base", "stress"):
                result = assess(r, orig[j], z, base[j])
                ok = result.pop("passed")
                ex2 = float(r["ex2"]) > 1e-8
                safe = int(r["be_loss"]) == 0
                tabs["acceptance"].append(
                    dict(
                        **header,
                        against=against,
                        **result,
                        previous=ok,
                        ex2=ex2,
                        safe=safe,
                        passed=ok and ex2 and safe,
                    )
                )
    series = [r for r in read(rolling, "rolling") if r["arm"] in CONTROL] + read(
        later, "rolling"
    )
    tabs["summary"] = list(bootstrap(series, months, variants=(*CONTROL, *ARMS)))
    tabs["windows"] = list(audit_roll(series, tabs["summary"]))
    for win in tabs["windows"]:
        g = [r for r in series if all(r[k] == win[k] for k in ("pool", "arm", "mode"))]
        for r in g:
            if r["start"] == date(RECENT) and r["arm"] in ARMS:
                b = accounts[r["pool"], "drive", "recent", r["mode"], r["arm"]]
                require(all(r[k] == b[k] for k in (r.keys() & b.keys())))
        win.update(
            positive_ex2=sum(min(float(r["net"]), float(r["ex2"])) > 1e-8 for r in g),
            positive_ex5=sum(min(float(r["net"]), float(r["ex5"])) > 1e-8 for r in g),
        )
    require(len(tabs["acceptance"]) == 192)
    tabs["audit"].append(
        dict(
            accounts=len(rows),
            trades=sum(map(len, fills.values())),
            rolling=sum(r["arm"] in ARMS for r in series),
            **{k: len(z) for k, z in tabs.items() if k != "audit"},
        )
    )
    for k, v in tabs.items():
        export(dest / (k + ".csv"), v)
    print(tabs["audit"])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
