"""Follow-up on both routes after observing full and recent results."""

import sys
from pathlib import Path

import numpy as np

from channel82_audit import bootstrap
from compare import export, loadcsv
from scale81_audit import group, key
from verify_minute import require
from wave71_audit import close


def explain(x, controls, after):
    ids = ("s", "origin", "side")

    def index(rows):
        z = {tuple(r[i] for i in ids): r for r in rows}
        require(len(z) == len(rows))
        return z

    old, new = index(controls), index(after)
    labels = {k: x[k] for k in ("pool", "window", "mode", "entry_rule", "arm")}
    rows = []
    for ix in sorted(old.keys() | new.keys()):
        a = old.get(ix)
        b = new.get(ix)
        amount = float(a["net"]) if a else 0
        result = float(b["net"]) if b else 0
        # Compare identical quantities before measuring turnover in the independent book.
        fixed = result * float(a["lots"]) / float(b["lots"]) if a and b else 0
        rows.append(
            dict(
                **labels,
                **dict(zip(ids, ix, strict=True)),
                market=(a or b)["m"],
                phase=b["phase"] if b else "skipped",
                prior=amount,
                current=result,
                kind="shared" if a and b else "new" if b else "removed",
                diff=result - amount,
                fixed=fixed - amount if a and b else 0,
                resize=result - fixed if a and b else 0,
                worse=int(amount < -1e-8 and result < amount - 1e-8 and bool(b)),
                fixed_worse=int(amount < -1e-8 and fixed < amount - 1e-8 and bool(b)),
                turned=int(bool(a) and amount >= -1e-8 and result < -1e-8),
                fresh=int(not a and result < -1e-8),
            )
        )
    close(float(x["net"]), sum(r["current"] for r in rows))
    for market in ("all", "stock", "crypto"):
        z = [r for r in rows if market == "all" or r["market"] == market]

        def total(k, z=z):
            return sum(r[k] for r in z)

        omitted = sum(r["diff"] for r in z if r["kind"] == "removed")
        added = sum(r["diff"] for r in z if r["kind"] == "new")
        close(total("fixed") + total("resize") + omitted + added, total("diff"))
        yield dict(
            **labels,
            market=market,
            prior=total("prior"),
            current=total("current"),
            gain=total("diff"),
            same_size=total("fixed"),
            resize=total("resize"),
            omitted=omitted,
            added=added,
            worse=total("worse"),
            fixed_worse=total("fixed_worse"),
            turned=total("turned"),
            fresh=total("fresh"),
            limit=sum(
                r["diff"] for r in z if r["phase"] == "limit" and r["kind"] == "shared"
            ),
            retry=sum(
                r["diff"] for r in z if r["phase"] == "retry" and r["kind"] == "shared"
            ),
            wins=sum(r["diff"] > 1e-8 for r in z),
            hurt=sum(r["diff"] < -1e-8 for r in z),
            ex3gain=total("diff")
            - sum(sorted([max(0, r["diff"]) for r in z], reverse=True)[:3]),
        )


def process(rolling, waits, folder):
    def read(d, k):
        return loadcsv(d / (k + ".csv"))

    more = read(folder, "rolling")
    require(len(more) == 3534)
    rolls = [r for r in read(rolling, "rolling") if r["arm"] == "guard"] + more
    ms = group(read(waits, "months"))
    summary = list(bootstrap(rolls, ms, ("guard", "either")))
    for r in summary:

        def selected(arm, r=r):
            return [
                float(x["net"])
                for x in rolls
                if x["pool"] == r["pool"] and x["mode"] == r["mode"] and x["arm"] == arm
            ]

        diff = np.array(selected(r["arm"])) - np.array(selected("guard"))
        r.update(better=int(sum(diff > 1e-8)), worse=int(sum(diff < -1e-8)))
    export(folder / "summary.csv", summary)
    z = group(read(waits, "trades"))
    result = []
    for x in read(waits, "accounts"):
        if x["arm"] != "guard":
            k = key(x)
            result.extend(explain(x, z[(*k[:-1], "guard")], z[k]))
    export(folder / "attribution.csv", result)


if __name__ == "__main__":
    process(*map(Path, sys.argv[1:]))
