"""Second audit: substitution, matched earlier history, common gates and roll stability."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export, loadcsv
from early83_audit import bootstrap, impact
from peers86_reconcile import audit_roll
from scale81_audit import group, key
from swing87_earlier import check
from swing87_engine import ARMS
from verify_minute import require
from wave71_audit import close

ALL = (*ARMS, "mid", "strict")


def equal(rows1, rows2):
    for p, q in zip(rows1, rows2, strict=True):
        require(len(p.keys() & q.keys()) > 10)
        require(all(p[k] == q[k] for k in p.keys() & q.keys()))


def assess(x, prior, z, before):
    def keyed(rows):
        return {(r["s"], r["drive"], r["side"]): float(r["net"]) for r in rows}

    b, a = keyed(before), keyed(z)
    require(len(b) == len(before) and len(a) == len(z))
    values = {
        "positive": float(x["net"]) > 0,
        "diverse": float(x["exday"]) > 0,
        "profit": float(x["net"]) >= float(prior["net"]) - 1e-8,
        "dd": float(x["dd"]) <= float(prior["dd"]) + 1e-8,
        "back": float(x["back"]) <= float(prior["back"]) + 1e-8,
        "clean": not any(v < min(0, b.get(k, 0)) - 1e-8 for k, v in a.items()),
        "protected": not any(int(r["tp"]) and float(r["net"]) < -1e-8 for r in z),
        "budget": all(float(r["risk"]) + float(r["net"]) >= -1e-8 for r in z),
    }
    return {**values, "passed": all(values.values())}


def read(folder, name):
    return loadcsv(folder / (name + ".csv"))


def main(source, rolling, review, frozen, extra, later, dest):
    check()
    dest.mkdir(exist_ok=True)
    require(not any(dest.iterdir()))
    tabs = defaultdict(list)
    accounts = {key(r): r for r in read(source, "accounts")}
    fills = group(read(source, "trades"))
    months = group(read(source, "months"))
    e = group(read(extra, "trades"))
    for i, z in group(read(extra, "months")).items():
        if i in months:
            require(z == months[i])
        else:
            months[i] = z
    seen = 0
    for r in read(extra, "accounts"):
        i = key(r)
        if i in accounts:
            require(i[-1] == "clock")
            equal([r], [accounts[i]])
            equal(e[i], fills[i])
            seen += 1
        else:
            accounts[i] = r
            fills[i] = e[i]
    require(seen == 104)
    results = {key(r): r for r in read(review, "impact") if r["against"] == "clock"}
    gates = {(key(r), r["against"]): r for r in read(review, "acceptance")}
    changes = group(read(extra, "changes"))
    for i in accounts:
        if i[-1] in ("clock", "guard") or i in results:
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
                if arm in ARMS:
                    require(
                        all(gates[i, against][k] == str(v) for k, v in accept.items())
                    )
                tabs["acceptance"].append(dict(**head, against=against, **accept))
    ref = read(rolling, "rolling")
    repeat = read(later, "rolling")
    equal(
        [r for r in ref if r["arm"] == "clock"],
        [r for r in repeat if r["arm"] == "clock"],
    )
    series = ref + [r for r in repeat if r["arm"] != "clock"]
    tabs["summary"] = list(bootstrap(series, months, variants=ALL))
    tabs["windows"] = list(audit_roll(series, tabs["summary"]))
    require(len(series) == 3534 * len(ALL))
    attribution = {key(r): r for r in read(frozen, "effects")}
    for i, eff in attribution.items():
        close(float(eff["net"]), float(results[i]["gain"]))
        close(float(eff["net"]), float(eff["fixed"]) + float(eff["feedback"]))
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
                    "shifted": sum(int(r["shifted"]) for r in batch),
                }
            )
    require(len(accounts) == (104 + 20) * len(ALL) and len(tabs["acceptance"]) == 288)
    report = {
        "accounts": len(accounts),
        "trades": sum(map(len, fills.values())),
        "rolling": len(series),
        "control": seen,
        "matched": len(attribution),
        **{k: len(v) for k, v in tabs.items()},
    }
    tabs["audit"] = [report]
    for k, r in tabs.items():
        export(dest / (k + ".csv"), r)
    print(report)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
