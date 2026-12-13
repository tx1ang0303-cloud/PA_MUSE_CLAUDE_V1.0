"""Independent account reconciliation, subgroup attribution and shared gates."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export
from early83_audit import bootstrap, impact
from peers86_reconcile import audit_roll
from scale81_audit import group, key
from swing87_results import assess, equal, read
from trend70_data import RECENT, date
from triangle88_extra import ARMS as LATER
from triangle88_extra import check
from triangle88_signal import ARMS
from verify_minute import require
from wave71_audit import close

ALL = (*ARMS, *LATER[2:])


def markets(z, head):
    for market in ("stock", "crypto"):
        for segment in ("all", "prior", "recent"):
            if segment != "all" and head["window"] != "full":
                continue
            sub = [
                r
                for r in z
                if r["m"] == market
                and (
                    segment == "all"
                    or (int(r["start"]) >= RECENT) == (segment == "recent")
                )
            ]
            dates = defaultdict(float)
            symbols = defaultdict(float)
            for r in sub:
                dates[date(int(r["start"]))] += float(r["net"])
                symbols[r["s"]] += float(r["net"])
            best = min(dates, key=lambda k: (-dates[k], k), default="")
            star = min(symbols, key=lambda s: (-symbols[s], s), default="")
            net = sum(dates.values())
            close(net, sum(symbols.values()))
            yield dict(
                **head,
                market=market,
                segment=segment,
                fills=len(sub),
                net=net,
                gross=sum(float(r["gross"]) for r in sub),
                fees=sum(float(r["fees"]) for r in sub),
                back=sum(float(r["back"]) for r in sub),
                days=len(dates),
                symbols=len(symbols),
                best=best,
                exday=net - dates.get(best, 0),
                star=star,
                exsymbol=net - symbols.get(star, 0),
            )


def main(source, rolling, review, extra, later, dest):
    check()
    dest.mkdir()
    tabs = defaultdict(list)
    for f in ("signals", "accounts", "trades", "orders", "decisions", "months", "days"):

        def base(path, f=f):
            return [r for r in read(path, f) if f == "signals" or r["arm"] in ARMS[:2]]

        require(base(source) == base(extra))

    def joined(f):
        return read(source, f) + [
            r for r in read(extra, f) if r["arm"] not in ("guard", "clock")
        ]

    rows = joined("accounts")
    accounts = {key(r): r for r in rows}
    require(len(rows) == len(accounts))
    fills = group(joined("trades"))
    months = group(joined("months"))
    require(fills.keys() <= accounts.keys() and accounts.keys() == months.keys())
    changes = group([r for r in joined("changes") if r["against"] == "clock"])
    results = {}
    for i in accounts:
        close(float(accounts[i]["net"]), sum(float(r["net"]) for r in months[i]))
        if i[-1] in ARMS[:2]:
            continue
        z = changes[i]
        base = (*i[:-1], "clock")
        out = impact(z, fills[base], fills[i])
        close(out["gain"], float(accounts[i]["net"]) - float(accounts[base]["net"]))
        results[i] = out
    for i, x in accounts.items():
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
        if arm not in ("guard", "clock"):
            out = results[i]
            tabs["impact"].append(
                dict(
                    **head,
                    **{
                        k: out[k]
                        for k in (
                            "gain",
                            "common",
                            "same_size",
                            "resize",
                            "added",
                            "omitted",
                            "fresh",
                            "worse",
                            "turned",
                        )
                    },
                )
            )
        if (
            w in ("recent", "full")
            and mode in ("base", "stress")
            and arm not in ("guard", "clock")
        ):
            for against in ("clock", "guard"):
                base = (*i[:-1], against)
                accept = assess(x, accounts[base], z, fills[base])
                tabs["acceptance"].append(dict(**head, against=against, **accept))
    ref = read(rolling, "rolling")
    repeat = read(later, "rolling")
    equal(
        [r for r in ref if r["arm"] in ARMS[:2]],
        [r for r in repeat if r["arm"] in ARMS[:2]],
    )
    series = ref + [r for r in repeat if r["arm"] not in ARMS[:2]]
    tabs["summary"] = list(bootstrap(series, months, variants=ALL))
    tabs["windows"] = list(audit_roll(series, tabs["summary"]))
    require(len(series) == 3534 * len(ALL))
    for r in series:
        if r["start"] == date(RECENT):
            account = accounts[r["pool"], "drive", "recent", r["mode"], r["arm"]]
            for k in r.keys() & account.keys():
                require(r[k] == account[k])
    counts = defaultdict(list)
    patterns = read(review, "patterns")
    for r in patterns:
        if r["source"] == "break":
            counts[r["pool"], r["window"], r["m"], r["narrow"]].append(r)
    for k, g in sorted(counts.items()):
        pool, w, m, n = k
        c = {
            x: sum(z["next_two"] == x for z in g)
            for x in ["inside1", "inside2", "held", "gap", "inactive", "censored"]
        }
        require(len(g) == sum(c.values()))
        tabs["breaks"].append(
            dict(pool=pool, window=w, market=m, narrow=n, raw=len(g), **c)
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
    require(
        len(accounts) == 124 * len(ALL)
        and len(tabs["acceptance"]) == 24 * (len(ALL) - 2)
    )
    report = dict(
        accounts=len(rows),
        trades=sum(map(len, fills.values())),
        rolling=len(series),
        patterns=len(patterns),
        **{k: len(v) for k, v in tabs.items()},
    )
    tabs["audit"] = [report]
    for k, r in tabs.items():
        export(dest / (k + ".csv"), r)
    print(report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
