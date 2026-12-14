"""Off-ledger review of paired outcomes. Never fed back into decisions."""

import sys
from collections import defaultdict
from pathlib import Path

from boost92_review import KEYS, audit, group
from compare import export
from edge93_review import compare, matched
from lock94_run import main_case
from lock94_trade import ARMS, check
from verify_minute import require
from wave71_audit import close


def split(z, base):
    before, after = matched(base), matched(z)
    require(before.keys() == after.keys())
    losses = wins = back = ref_back = decline = 0.0
    locked = rescued = missed = deeper = less = more = moved = first = flips = 0
    for i, r in before.items():
        a = after[i]
        require(
            all(
                a[k] == r[k]
                for k in ("side", "initial", "fill", "start", "stop", "u", "lots")
            )
        )
        require(int(a["end"]) <= int(r["end"]))
        x, y = float(r["net"]), float(a["net"])
        loss = y < min(x, 0) - 1e-8
        deeper += int(loss)
        decline += min(0, y - min(x, 0))
        rescued += int(x < 0 <= y)
        missed += int(y < 0 <= x)
        flips += int(float(a["peak"]) > 1e-8 and y < -1e-8)
        if x < 0:
            losses += y - x
        else:
            wins += y - x
        more += int(y > x + 1e-8)
        less += int(y < x - 1e-8)
        moved += int(a["end"] != r["end"])
        locked += int(a["locks"] != "[]")
        first += int(a["profit"] == "1" and y < 0)
        back += float(a["back"])
        ref_back += float(r["back"])
    return {
        "n": len(z),
        "locked": locked,
        "moved": moved,
        "better": more,
        "worse": less,
        "loss_change": losses,
        "winner_change": wins,
        "fixed_net": losses + wins,
        "fixed_back": back - ref_back,
        "rescued": rescued,
        "negative": missed,
        "deeper": deeper,
        "extra_loss": decline,
        "positive_loss": flips,
        "profit_loss": first,
    }


def main(src, review, dest):
    check()
    dest.mkdir()
    ac, ts, ds, mo, fixed = [
        group(src, n) for n in ("accounts", "trades", "days", "months", "fixed")
    ]
    checked = group(review, "audit")
    out = defaultdict(list)
    require(
        set(ac) == set(ds) == set(mo) and set(ts) <= set(ac) and set(fixed) <= set(ac)
    )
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
        a, b = audit(k, row, ts[k], ds[k], mo[k])
        out["stability"].append(a)
        out["returns"].extend(b)
        main = main_case(*k[:3])
        if main:
            require(k in fixed)
        else:
            require(k not in fixed)
        if k[-1] == "bank":
            if main:
                require(ts[k] == fixed[k])
            continue
        ref = (*k[:3], "bank")
        q = compare(ts[k], ts[ref], h)
        delta = {
            n: float(row[n]) - float(ac[ref][0][n])
            for n in ("net", "dd", "back", "worst")
        }
        close(q["shared_change"] + q["added"] - q["removed"], delta["net"])
        out["pairs"].append(q)
        basic = (
            min(float(row["net"]), float(row["ex2"])) > 0
            and delta["net"] > 1e-8
            and delta["dd"] <= 1e-8
            and delta["back"] <= 1e-8
            and delta["worst"] >= -1e-8
            and int(row["partial_loss"]) + int(row["over"]) == 0
        )
        if main:
            f = split(fixed[k], fixed[ref])
            out["fixed_delta"].append(h | f | {"other": delta["net"] - f["fixed_net"]})
            passed = (
                basic and not f["deeper"] and not f["profit_loss"] and not q["deeper"]
            )
            out["gates"].append(
                h
                | delta
                | {
                    "ex2": row["ex2"],
                    "over": row["over"],
                    "partial_loss": row["partial_loss"],
                    "fixed_deeper": f["deeper"],
                    "matched_deeper": q["deeper"],
                    "account_ok": int(basic),
                    "passed": int(passed),
                }
            )
    for n, seq in out.items():
        export(dest / (n + ".csv"), seq)
    for arm in ARMS[1:]:
        rs = [r for r in out["gates"] if r["arm"] == arm]
        require(len(rs) == 16)
        print(
            arm, sum(r["passed"] for r in rs), sum(r["account_ok"] for r in rs), len(rs)
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
