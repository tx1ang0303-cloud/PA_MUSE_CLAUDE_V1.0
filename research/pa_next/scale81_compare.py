"""Compare stops on identical quantities and separate participation effects."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from compare import export
from floor72_audit import align
from scale81_audit import key, main
from scale81_shared import check_addendum
from verify_minute import require
from wave71_audit import close


def read(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["entry_rule"] == "drive":
                yield r


def baseline(a, b):
    for name in ("accounts", "trades", "orders", "months", "days"):

        def ref(path, name=name):
            return (r for r in read(path, name) if r["arm"] in ("guard", "one"))

        for x, y in zip(ref(a), ref(b), strict=True):
            align([x], [y])


def tickets(folder):
    groups = defaultdict(dict)
    for r in read(folder, "trades"):
        if int(r["add_opened"]):
            ix = r["s"], r["side"], r["start"], r["add_opened"]
            require(ix not in groups[key(r)])
            groups[key(r)][ix] = r
    return groups


def compare(parent, a, b, out):
    check_addendum()
    baseline(a, b)
    main(parent, b, None, out, shared=True)
    old = tickets(a)
    new = tickets(b)
    rows = []
    for r in read(a, "accounts"):
        if "_" not in r["arm"]:
            continue
        x, y = old[key(r)], new[key(r)]
        matching = x.keys() & y.keys()
        previous = current = resized = 0.0
        for index in sorted(matching):
            u, v = x[index], y[index]
            close(float(u["add_price"]), float(v["add_price"]))
            previous += float(u["add_net"])
            current += float(v["add_net"])
            resized += (
                float(u["add_net"]) * float(v["add_units"]) / float(u["add_units"])
            )
        before = sum(float(u["add_net"]) for u in x.values())
        after = sum(float(v["add_net"]) for v in y.values())
        close(before, float(r["add_net"]))
        rows.append(
            dict(
                {k: r[k] for k in ("pool", "entry_rule", "window", "mode", "arm")},
                old=len(x),
                new=len(y),
                matched=len(matching),
                before=before,
                after=after,
                volume=resized - previous,
                exit=current - resized,
                participation=(after - current) - (before - previous),
            )
        )
    export(out / "comparison.csv", rows)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
