"""Paired account attribution, selection costs and concentration checks."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from boost92_review import KEYS, audit, group
from compare import export
from pause95_signal import ARMS, PAUSES, check
from trend70_data import date
from verify_minute import require
from wave71_audit import close


def major(pool, w, mode):
    if (pool, w) == ("joint", "common"):
        return mode in ("minute", "minute_stress")
    return mode in ("base", "stress") and (pool, w) in {
        ("joint", "full"),
        ("joint", "recent"),
        ("transfer", "year"),
        ("annual", "year"),
        ("annual", "second"),
        ("next", "year"),
        ("fresh", "year"),
        ("side", "year"),
        ("side", "second"),
    }


def matched(seq):
    z = {(r["s"], r["initial"], r["source"]): r for r in seq}
    require(len(z) == len(seq))
    return z


def net(z):
    return float(z["net"])


def compare(seq, ref, days, orig):
    a, b = matched(seq), matched(ref)
    shared = sorted(a.keys() & b.keys())
    added = sorted(a.keys() - b.keys())
    gone = sorted(b.keys() - a.keys())
    for k in shared:
        require(
            all(
                a[k][q] == b[k][q]
                for q in ("stop", "original", "side", "score", "start", "fill")
            )
        )
    top = sorted(b, key=lambda i: -net(b[i]))[:10]
    winners = [i for i in top if net(b[i]) > 0]
    require([d["t"] for d in days] == [d["t"] for d in orig])
    delta = np.array(
        [
            float(a1["change"]) - float(b1["change"])
            for a1, b1 in zip(days, orig, strict=True)
        ]
    )
    # Fixed non-overlapping 28-day paired block totals. Remainder excluded from this diagnostic only.
    n = len(delta) // 28
    if n:
        blocks = delta[: n * 28].reshape(n, 28).sum(axis=1)
        draws = np.random.default_rng(95001).choice(blocks, size=(4000, n)).sum(axis=1)
        low, high = np.quantile(draws, [0.025, 0.975])
    else:
        blocks = np.array([])
        low = high = ""
    shifts = defaultdict(float)
    for i, grouping in ((1, seq), (-1, ref)):
        for v in grouping:
            shifts[date(int(v["start"]))] += i * net(v)
    best = sorted(shifts.values(), reverse=True)
    close(sum(best), float(delta.sum()))
    return {
        "shared": len(shared),
        "added_n": len(added),
        "gone_n": len(gone),
        "new_net": sum(net(a[k]) for k in added),
        "new_losses": sum(net(a[k]) < 0 for k in added),
        "lost_net": sum(net(b[k]) for k in gone),
        "common_delta": sum(net(a[k]) - net(b[k]) for k in shared),
        "worse": sum(net(a[k]) < min(net(b[k]), 0) - 1e-8 for k in shared),
        "top_n": len(winners),
        "top_missed": sum(i not in a for i in winners),
        "top_missing_net": sum(net(b[i]) for i in winners if i not in a),
        "ex_best2_delta": sum(best[2:]),
        "blocks": n,
        "up": int((blocks > 1e-8).sum()),
        "down": int((blocks < -1e-8).sum()),
        "lo": low,
        "hi": high,
    }


def main(src, review, dest):
    check()
    dest.mkdir()
    ac, ts, ds, mo, signals, events = [
        group(src, n)
        for n in ("accounts", "trades", "days", "months", "signals", "orders")
    ]
    checked = group(review, "audit")
    out = defaultdict(list)
    require(set(ac) == set(ds) == set(mo) and set(ts) <= set(ac))
    for k, rows in ac.items():
        require(len(rows) == 1 and k[3] in ARMS)
        row = rows[0]
        h = dict(zip(KEYS, k))
        if k in checked:
            require(
                len(checked[k]) == 1
                and checked[k][0]["fills"] == row["fills"]
                and checked[k][0]["plans"] == row["sent"]
            )
        else:
            require(int(row["fills"]) == int(row["sent"]) == 0)
        r, m = audit(k, row, ts[k], ds[k], mo[k])
        out["stability"].append(r)
        out["returns"].extend(m)
        paid = {(q["s"], q["t"]) for q in ts[k]}
        submitted = {
            (q["s"], q["decision"]) for q in events[k] if q["action"] == "pending"
        }
        require(paid <= submitted and len(paid) == len(ts[k]))
        for source in ("existing", *PAUSES):
            sig = [
                q
                for q in signals[k]
                if (
                    q["source"] not in PAUSES
                    if source == "existing"
                    else q["source"] == source
                )
            ]
            ids = {(q["s"], q["t"]) for q in sig}
            if ids:
                deals = [q for q in ts[k] if (q["s"], q["t"]) in ids]
                byday = defaultdict(float)
                for t in deals:
                    byday[date(int(t["start"]))] += net(t)
                out["source"].append(
                    h
                    | {
                        "source": source,
                        "signals": len(ids),
                        "pending": len(ids & submitted),
                        "filled": len(ids & paid),
                        "win": sum(net(q) > 0 for q in deals),
                        "crypto": sum(net(q) for q in deals if q["m"] == "crypto"),
                        "stock": sum(net(q) for q in deals if q["m"] == "stock"),
                        "ex2": sum(sorted(byday.values(), reverse=True)[2:]),
                        **{
                            v: sum(float(q[v]) for q in deals)
                            for v in ("gross", "fees", "funding", "net", "back")
                        },
                    }
                )
        if k[-1] == "bank":
            continue
        ref = (*k[:3], "bank")
        q = compare(ts[k], ts[ref], ds[k], ds[ref])
        changes = {
            n: float(row[n]) - float(ac[ref][0][n])
            for n in ("net", "dd", "back", "worst")
        }
        close(q["common_delta"] + q["new_net"] - q["lost_net"], changes["net"])
        out["pairs"].append(h | q)
        passed = (
            min(float(row["net"]), float(row["ex2"])) > 0
            and changes["net"] > 1e-8
            and changes["dd"] <= 1e-8
            and changes["back"] <= 1e-8
            and changes["worst"] >= -1e-8
            and int(row["partial_loss"]) + int(row["over"]) + q["worse"] == 0
        )
        out["gates"].append(
            h
            | changes
            | {
                "main": int(major(*k[:3])),
                "ex2": row["ex2"],
                "over": row["over"],
                "partial_loss": row["partial_loss"],
                "worse": q["worse"],
                "passed": int(passed),
            }
        )
    for n, seq in out.items():
        export(dest / (n + ".csv"), seq)
    for arm in ARMS[1:]:
        rows = [z for z in out["gates"] if z["arm"] == arm and z["main"]]
        require(len(rows) == 20)
        print(arm, sum(z["passed"] for z in rows), len(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
