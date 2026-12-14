"""Independent slot-by-slot replay from CSV. Entry/exit criteria are already validated upstream."""

import sys
from collections import Counter, defaultdict
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from boost92_review import group
from compare import export
from pause95_review import major, matched
from slots99_book import check
from trend70_data import date
from value75_panel import panel
from verify_minute import require
from wave71_audit import close


def cost(r, spec):
    d = int(r["side"])
    e = float(r["entry"])
    loss = float(r["stop"])
    pay = e + d * e * 0.0005
    out = (loss - d * e * 0.02) * (1 - d * 0.0005)
    unit = d * (pay - out) + 0.0019 * (pay + out)
    ct = float(spec["ctVal"])
    lots = Decimal(spec["lotSz"])
    mini = (
        (Decimal(spec["minSz"]) / lots).to_integral_value(rounding=ROUND_CEILING)
        * lots
        * 2
    )
    return float(mini), ct, unit, max(pay, e), pay


def allocation(p, spec, base, used, risk):
    least, ct, unit, price, _pay = cost(p, spec)
    # Test minimum affordability, then check no larger integer pair fits.
    available = min(base / 400, base / 80 - risk)
    remaining = 0.9 * base - used
    return (
        least * ct * unit <= available + 1e-10
        and least * ct * price <= remaining + 1e-10,
        (available, remaining, ct, unit, price),
    )


def audit(arm, ps, ds, logs, refs, specs):
    require(len(ps) == len(ds))
    req = defaultdict(list)
    after = defaultdict(list)
    pos = defaultdict(list)
    before = defaultdict(list)
    late = arm in ("quota", "both")
    for z in logs:
        t = int(z["t"])
        act = z["action"]
        if act in ("pending", "replace"):
            pos[t].append(z)
        elif act == "fill":
            after[t].append(z)
        else:
            before[t].append(z)
    for p, q in zip(
        sorted(ps, key=lambda z: (int(z["t"]), -float(z["score"]), z["s"])),
        ds,
        strict=True,
    ):
        require(all(p[k] == q[k] for k in ("t", "s", "source", "score")))
        score = float(p["raw_score"])
        s = p["s"]
        minimum, ct, unit, price, e = cost(p, specs[s])
        iso = refs[s, p["t"], p["source"]]
        for k, v in (
            ("min_lots", minimum),
            ("min_nominal", minimum * ct * price),
            ("min_loss_reserve", minimum * ct * unit),
        ):
            close(float(iso[k]), v)
        ok, _ = allocation(p, specs[s], 500, 0, 0)
        require(ok == (iso["state"] != "budget"))
        if arm == "yield":
            goal = 3 * float(p["entry"]) - 2 * float(p["stop"])
            score = (int(p["side"]) * (goal - e) - 0.0019 * (goal + e)) / unit
        if arm in ("priority", "both") and p["source"] == "double":
            score -= 10
        close(score, float(p["score"]))
        req[int(q["t"])].append((p, q))
    live = {}
    counts = Counter()
    for t in sorted(set(req) | set(before) | set(pos) | set(after)):
        for z in before[t]:
            o = live.pop(z["s"])
            require(
                o["opened"] == (z["action"] == "exit") and o["when"] == z["decision"]
            )
        events = iter(pos[t])
        for p, q in req[t]:
            s = p["s"]
            score = float(p["score"])
            held = {k for k, v in live.items() if v["opened"]}
            waiting = set(live) - held
            require(
                held == set(q["opened"].split())
                and waiting == set(q["pending"].split())
                and len(live) == int(q["slots_before"])
            )
            group0 = {k for k, v in live.items() if v["source"] == "double"}
            required = {s} if s in waiting else set()
            if late and p["source"] == "double":
                required |= group0
            why = q["verdict"]
            if why == "paused":
                continue
            if s in held:
                require(why == "held")
                continue
            if required & held or len(required) > 1:
                require(why == "cap")
                continue
            if len(live) == 5 and not waiting:
                require(why == "full")
                continue
            victim = next(iter(required), None)
            if victim is None and len(live) == 5:
                victim = min(waiting, key=lambda v: (live[v]["score"], v))
            require(q["target"] == (victim or ""))
            if victim:
                close(float(q["target_score"]), live[victim]["score"])
                if score <= live[victim]["score"]:
                    require(why == "priority")
                    continue
            kept = [z for k, z in live.items() if k != victim]
            used = sum(z["nominal"] for z in kept)
            risk = sum(z["risk"] for z in kept)
            close(used, float(q["nominal_before"]))
            close(risk, float(q["reserve_before"]))
            fits, (money, notional, ct, unit, price) = allocation(
                p, specs[s], float(q["base"]), used, risk
            )
            if not fits:
                require(why == "budget")
                continue
            require(why == "pending")
            if victim:
                prev = live.pop(victim)
                z = next(events)
                require(
                    z["s"] == victim
                    and z["action"] == "replace"
                    and not prev["opened"]
                    and prev["when"] == z["decision"]
                )
                counts["swaps"] += 1
            z = next(events)
            require(
                z["s"] == s and z["action"] == "pending" and z["decision"] == p["t"]
            )
            q0 = float(z["risk"]) / unit
            pair = 2 * float(specs[s]["lotSz"]) * ct
            close(q0, round(q0 / pair) * pair)
            require(
                q0 * unit <= money + 1e-8
                and q0 * price <= notional + 1e-8
                and (
                    (q0 + pair) * unit > money - 1e-8
                    or (q0 + pair) * price > notional - 1e-8
                )
            )
            close(float(z["nominal"]), used + q0 * price)
            live[s] = {
                "when": p["t"],
                "score": score,
                "nominal": q0 * price,
                "risk": float(z["risk"]),
                "opened": False,
                "source": q["source"],
            }
            require(
                len(live) <= 5
                and (
                    not late or sum(u["source"] == "double" for u in live.values()) <= 1
                )
            )
        require(next(events, None) is None)
        for z in after[t]:
            u = live[z["s"]]
            require(not u["opened"] and u["when"] == z["decision"])
            u["opened"] = True
    require(not live)
    return counts["swaps"]


def main(parent, folder, dest):
    check()
    dest.mkdir()
    _, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    accounts, signals, logs, ds, ts, iso, pairs = [
        group(folder, k)
        for k in (
            "accounts",
            "signals",
            "orders",
            "decisions",
            "trades",
            "isolated",
            "pairs",
        )
    ]
    result = []
    diff = []
    change = []
    for k, rows in accounts.items():
        pool, w, m, arm = k
        h = {"pool": pool, "window": w, "mode": m, "arm": arm}
        ctrl = (*k[:3], "base")
        r = rows[0]
        b = accounts[ctrl][0]
        comp = pairs[k][0]
        refs = {(x["s"], x["t"], x["source"]): x for x in iso[*k[:3], "diagnostic"]}
        count = audit(arm, signals[k], ds[k], logs[k], refs, specs)
        require(int(r["replaced"]) == count)
        original = matched(ts[ctrl])
        selected = matched(ts[k])
        for i in sorted(set(original) | set(selected)):
            v = original.get(i)
            u = selected.get(i)
            x = v or u
            if v and u:
                require(v["start"] == u["start"] and v["side"] == u["side"])
                if v["net"] == u["net"]:
                    continue
            n0 = float(v["net"]) if v else 0.0
            n1 = float(u["net"]) if u else 0.0
            change.append(
                {
                    **h,
                    "s": x["s"],
                    "source": x["source"],
                    "t": x["t"],
                    "date": date(int(x["t"])),
                    "effect": n1 - n0,
                    "base_net": n0,
                    "new_net": n1,
                    "type": "resize" if v and u else "add" if u else "lost",
                }
            )
        counts = Counter()
        queue = {(x["s"], x["t"]): x for x in ds[k]}
        for p in signals[k]:
            q = queue[p["s"], p["t"]]
            s = refs[p["s"], p["t"], p["source"]]
            if q["verdict"] == "budget":
                if s["state"] == "budget":
                    counts["lot"] += 1
                else:
                    counts["remaining"] += 1
            if q["verdict"] != "pending":
                counts[q["verdict"]] += 1
            if p["source"] == "double" and q["verdict"] == "cap":
                counts["double_cap"] += 1
        floor_misses = 0
        for t in ts[k]:
            alone = refs[t["s"], t["t"], t["source"]]
            require(
                alone["start"] == t["start"]
                and float(t["lots"]) <= float(alone["lots"]) + 1e-10
            )
            if int(t["profit"]) and float(t["net"]) < float(t["half_net"]) - 1e-8:
                floor_misses += 1
        gate = (
            float(r["net"]) > 0
            and float(r["change_net"]) > 1e-8
            and float(r["change_worst"]) >= -1e-8
            and float(r["change_dd"]) <= 1e-8
            and float(r["change_back"]) <= 1e-8
            and int(r["positive_loss"]) <= int(b["positive_loss"])
            and not any(
                int(x)
                for x in (
                    comp["new_losses"],
                    comp["worse"],
                    r["over"],
                    r["partial_loss"],
                )
            )
        )
        focus = major(pool, w, m) or (
            pool in ("side23", "side24") and m in ("base", "stress")
        )
        detail = {
            name: counts[name]
            for name in (
                "held",
                "priority",
                "full",
                "cap",
                "budget",
                "lot",
                "remaining",
                "paused",
            )
        }
        result.append(
            {
                **r,
                **comp,
                **detail,
                "floor_misses": floor_misses,
                "major": int(focus),
                "pass": int(gate),
            }
        )
        if pool == "joint":
            for p in signals[k]:
                q = queue[p["s"], p["t"]]
                s = refs[p["s"], p["t"], p["source"]]
                diff.append(
                    {
                        **h,
                        **q,
                        "min_loss_reserve": s["min_loss_reserve"],
                        "min_nominal": s["min_nominal"],
                        "state": s["state"],
                        "isolated_net": s["net"],
                        "raw_score": p["raw_score"],
                        "entry": p["entry"],
                        "stop": p["stop"],
                    }
                )
    require(len(result) == 738)
    export(dest / "review.csv", result)
    export(dest / "changes.csv", change)
    export(dest / "queue.csv", diff)
    print(
        len(result),
        sum(map(len, ds.values())),
        sum(map(len, ts.values())),
        sum(map(len, logs.values())),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
