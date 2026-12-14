"""Group audit and paired attribution. All outcomes read after execution."""

import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from boost92_review import KEYS, audit, group
from compare import export
from edge93_signal import ARMS, check
from verify_minute import require
from wave71_audit import close


def pos(v):
    q = (float(v["original"]) - float(v["level"])) / (
        float(v["original"]) - float(v["stop"])
    )
    return "near" if q < 0.25 else "far" if q >= 0.5 else "middle"


def matched(seq):
    z = {(r["s"], r["initial"]): r for r in seq}
    require(len(z) == len(seq))
    return z


def compare(new, ref, h):
    a, b = matched(new), matched(ref)
    shared = sorted(a.keys() & b.keys())
    added = sorted(a.keys() - b.keys())
    gone = sorted(b.keys() - a.keys())

    def net(v):
        return float(v["net"])

    def total(index, keys, field="net"):
        return sum(float(index[k][field]) for k in keys)

    for k in shared:
        require(all(a[k][q] == b[k][q] for q in ("stop", "original", "side", "score")))
    return h | {
        "shared": len(shared),
        "gained": len(added),
        "missed": len(gone),
        "before": total(b, shared),
        "after": total(a, shared),
        "added": total(a, added),
        "removed": total(b, gone),
        "shared_change": total(a, shared) - total(b, shared),
        "positive_gone": sum(net(b[k]) > 0 for k in gone),
        "negative_added": sum(net(a[k]) < 0 for k in added),
        "deeper": sum(net(a[k]) < min(net(b[k]), 0) - 1e-8 for k in shared),
        "same_way": sum(net(a[k]) > net(b[k]) + 1e-8 for k in shared),
        "delta_fee": total(a, shared, "fees") - total(b, shared, "fees"),
        "delta_carry": total(a, shared, "funding") - total(b, shared, "funding"),
    }


def main(src, review, dest):
    check()
    dest.mkdir()
    ac = group(src, "accounts")
    trades = group(src, "trades")
    days = group(src, "days")
    mo = group(src, "months")
    checked = group(review, "audit")
    out = defaultdict(list)
    require(set(ac) == set(days) == set(mo) and set(trades) <= set(ac))
    for k, arr in ac.items():
        require(len(arr) == 1 and k[-1] in ARMS)
        row = arr[0]
        if k in checked:
            require(
                len(checked[k]) == 1
                and checked[k][0]["fills"] == row["fills"]
                and checked[k][0]["plans"] == row["sent"]
            )
        else:
            require(int(row["fills"]) == int(row["sent"]) == 0)
        ts = trades[k]
        a, b = audit(k, row, ts, days[k], mo[k])
        out["stability"].append(a)
        out["returns"].extend(b)
        h = dict(zip(KEYS, k))
        groupby = defaultdict(list)
        for z in ts:
            groupby["all"].append(z)
            groupby[z["source"]].append(z)
            groupby[pos(z)].append(z)
        for q, zz in groupby.items():
            net = [float(z["net"]) for z in zz]
            out["bands"].append(
                h
                | {
                    "band": q,
                    "n": len(zz),
                    "loss": sum(v < 0 for v in net),
                    "net": sum(net),
                    "worst": min(net),
                    "back": sum(float(t["back"]) for t in zz),
                    "nominal": median(float(t["nominal"]) for t in zz),
                    "distance": median(
                        100
                        * abs(float(t["entry"]) - float(t["stop"]))
                        / float(t["entry"])
                        for t in zz
                    ),
                }
            )
        if k[-1] == "bank":
            continue
        main = (
            k[:2]
            in (
                ("joint", "full"),
                ("joint", "recent"),
                ("transfer", "year"),
                ("annual", "year"),
                ("annual", "second"),
                ("next", "year"),
            )
            and k[2] in ("base", "stress")
        ) or (k[:2] == ("joint", "common") and "minute" in k[2])
        for ctrl in ("bank", "subset") if k[-1] == "level" else ("bank",):
            ref = (*k[:3], ctrl)
            q = compare(ts, trades[ref], h | {"control": ctrl})
            diff = {
                n: float(row[n]) - float(ac[ref][0][n])
                for n in ("net", "dd", "back", "worst")
            }
            close(q["shared_change"] + q["added"] - q["removed"], diff["net"])
            out["pairs"].append(q)
            if ctrl == "bank":
                passed = (
                    min(float(row["net"]), float(row["ex2"])) > 0
                    and diff["net"] > 1e-8
                    and diff["dd"] <= 1e-8
                    and diff["back"] <= 1e-8
                    and diff["worst"] >= -1e-8
                    and int(row["partial_loss"]) + int(row["over"]) == 0
                )
                out["gates"].append(
                    h
                    | dict(
                        main=int(main),
                        **diff,
                        ex2=row["ex2"],
                        over=row["over"],
                        partial_loss=row["partial_loss"],
                        passed=int(passed),
                    )
                )
    for n, seq in out.items():
        export(dest / (n + ".csv"), seq)
    for arm in ARMS[1:]:
        z = [r for r in out["gates"] if r["main"] and r["arm"] == arm]
        require(len(z) == 14)
        print(arm, sum(r["passed"] for r in z), len(z))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
