"""Check orders from raw prices, then separate exits on unchanged fills from slot effects."""

import json
import sys
from collections import defaultdict
from math import ceil, floor
from pathlib import Path

from boost92_data import load as annual
from boost92_review import group
from climax98_data import load as year24
from compare import export
from edge93_audit import peak
from edge93_data import load as newer
from floor72_run import MAIN, MINUTE
from lock94_data import load as fresh
from pause95_data import load as side
from pause95_review import major, matched
from pause95_stock import unpack
from quality97_data import load as blind
from recover100_cooldown import ALL, Extension, check
from swing87_engine import policy
from swing87_more import strings
from tranche90_audit import inspect
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close
from wave71_rank import FOUR


def quote_check(z, arm, step, fee, tick, tape, rates):
    # Rebuild only the prefix before the first ordinary 1R or intervention.
    d, start, end, part = map(int, [z["side"], z["start"], z["end"], z["part"]])
    e, u, stop = map(float, [z["fill"], z["u"], z["stop"]])
    risk = d * (e - stop)
    left = tape[:, 0].searchsorted(start)
    last = e
    live = 0.0
    positive = False
    q = u
    bank = -u * fee * e
    prev = expires = ties = 0
    cutting = False
    expected = []
    fill = ""
    ix = left
    actual = json.loads(z["quotes"])
    for t in range(start, min(end, start + 86400), step):
        if t != start:
            bank -= q * d * rates.get(t, 0.0) * last
        at = t + step
        if live and t >= expires:
            live = 0.0
        r = tape[ix] if ix < len(tape) and tape[ix, 0] == t else None
        ix += int(r is not None)
        if r is None or r[5] <= 0:
            continue
        o, last = r[1], r[4]
        hi, lo = (r[2], r[3]) if d == 1 else (r[3], r[2])
        if t == start and int(z["intrabar"]):
            hi = d * max(d * e, d * last)
        touched = live and d * (hi - live) >= tick * 0.99999
        if d * (lo - stop) <= 0:
            ties += int(bool(touched))
            break
        if cutting:
            require(not live and q == u and z["trim"] == "defense" and part == at)
            close(o, float(z["partial"]))
            q = u * 0.5
            bank += q * (d * (o - e) - fee * o)
            cutting = False
        if touched:
            fill = expected[-1][1]
            require(int(z["executed"]) == at)
            close(live, float(z["rebound_px"]))
            if fill == "half":
                require(z["trim"] == "rebound" and part == at)
                close(live, float(z["partial"]))
            else:
                require(z["tag"] == "recovery" and end == at)
                close(live, float(z["exit"]))
            break
        if at == expires:
            live = 0.0
        if at >= end or d * (hi - e) >= risk:
            break
        if q == u and at % FOUR == 0 and d * (last - e) <= -risk / 2:
            cutting = True
            live = 0.0
        value = bank + q * (d * (last - e) - fee * last)
        if at % 900 == 0 and value > 1e-8:
            positive = True
        if (at - start) % FOUR:
            continue
        below = d * (last - e) < 0
        ok = below and prev == at - FOUR
        prev = at if below else 0
        if not ok or value >= 0 or cutting or arm == "base":
            continue
        if at - start < (72000 if arm == "late" else 43200):
            continue
        if not positive and arm not in ("any", "wait_any", "unwind"):
            continue
        if q < u:
            if arm not in ("combined", "defense", "unwind"):
                continue
            action = "rest"
        elif arm in ("defense", "unwind"):
            continue
        elif arm in ("whole", "wait", "wait_any"):
            action = "whole"
        else:
            action = "half"
        need = 0.0005 * e * u
        # From current liquidation value, independently solve using incremental proceeds.
        raw = last + d * (need - value) / q / (1 - d * fee)
        lots = ceil(raw / tick - 1e-7) if d == 1 else floor(raw / tick + 1e-7)
        px = round(lots * tick, 12)
        first = (
            ceil((e + d * 2 * risk) / tick - 1e-7)
            if d == 1
            else floor((e + d * 2 * risk) / tick + 1e-7)
        ) * tick
        if (
            px <= 0
            or d * (px - last) < tick * 0.99999
            or d * (first - px) < tick * 0.99999
        ):
            continue
        require(not live)
        expected.append([at, action, px])
        live, expires = px, at + FOUR
    if expected != actual or fill != z["action"] or ties != int(z["ties"]):
        raise ValueError(
            (z["s"], z["mode"], arm, start, expected, actual, fill, z["action"], ties)
        )
    if not fill:
        require(not int(z["executed"]) and not float(z["rebound_px"]))


def counterfactual(row, plan, arm, specs, a, rates, rule, hi):
    q = tuple(float(row[k]) for k in ("lots", "u", "risk", "nominal"))
    tick = float(specs[plan.s]["tickSz"])
    pos = Extension(plan, rule, tick, q, specs=specs, variant=arm)
    ix = int(a[:, 0].searchsorted(plan.t))
    for t in range(plan.t, hi, rule.bar):
        real = ix < len(a) and a[ix, 0] == t
        pos.step(t, a[ix] if real else None, rates.get(t, 0.0), t + rule.bar == hi)
        ix += int(real)
        if pos.tag:
            z = strings(pos.ledger())
            require(z["start"] == row["start"] and z["fill"] == row["fill"])
            return z
    raise ValueError(plan.s)


def guard(rows, ts, arm):
    blocked = 0
    for r in rows:
        expected = arm.startswith("wait") or arm == "unwind"
        t = int(r["t"])
        restriction = expected and any(
            x["s"] == r["s"]
            and x["action"]
            and int(x["end"]) <= t < int(x["start"]) + 86400
            for x in ts
        )
        if r["verdict"] == "cooldown":
            require(restriction)
            blocked += 1
        elif restriction:
            require(r["verdict"] == "paused")
    return blocked


def trial(
    parent,
    folder,
    job,
    windows,
    signals,
    tabs,
    accounts,
    trades,
    decisions,
    pairs_table,
):
    pool = "joint" if job.startswith("minute") else job
    raw, specs, _ = panel(
        parent / "raw/baseline",
        parent / "raw/outside",
        pool if pool in ("original", "outside") else "joint",
    )
    minutes = None
    if pool == "paired":
        sections = {w: d for w, _, d, *_ in pairs(parent)}
    if pool == "transfer":
        raw = transfer(folder / "external")
    if pool == "annual":
        raw = annual(folder / "year22")
    if pool == "next":
        raw = newer(folder / "year23")
    if pool == "fresh":
        raw = fresh(folder / "year24")
    if pool == "side":
        raw = side(folder / "side22")
    if pool == "side23":
        raw = blind(folder / "side23")
    if pool == "side24":
        raw = year24(folder / "side24")
    for key, info in windows.items():
        if key[0] != pool:
            continue
        _, w, m, book = key
        if job != (m + "_" + book if "minute" in m else pool):
            continue
        if pool == "paired":
            raw = sections[w]
        hi = int(info[0]["hi"])

        plans = [unpack(z) for z in signals[key]]
        if "minute" in m and minutes is None:
            minutes = load(parent, folder / "fine", raw, plans)
        d = minutes if "minute" in m else raw
        opts = dict((MAIN | MINUTE)[m])
        opts.pop("delay", 0)
        rates = {s: dict(f) for s, (_, f) in d.items()}
        plan = {(p.s, p.t): p for p in plans}
        rule = policy("clock", plans, opts)
        for arm in ALL:
            k = pool, w, m, arm
            r = accounts[k][0]
            h = {x: r[x] for x in ("pool", "window", "mode", "arm")}
            baseline = (*k[:3], "base")
            b = accounts[baseline][0]
            ref = matched(trades[baseline])
            actual = matched(trades[k])
            blocked = guard(decisions[k], trades[k], arm)
            require(len(decisions[k]) == len(plans))
            stats = pairs_table[k][0]
            for z in actual.values():
                s = z["s"]
                if arm != "base":
                    quote_check(
                        z,
                        arm,
                        rule.bar,
                        rule.fee / 10000,
                        float(specs[s]["tickSz"]),
                        d[s][0],
                        rates[s],
                    )
                elif z["quotes"] != "[]" or z["action"]:
                    raise ValueError(s)
            cnt = defaultdict(int)
            fixed = lost = saved = 0.0
            for identity in sorted(ref):
                v = ref[identity]
                s = v["s"]
                q = actual.get(identity)
                if q:
                    require(q["start"] == v["start"] and q["fill"] == v["fill"])
                if q and q["lots"] == v["lots"]:
                    same = q
                else:
                    cnt["rerun"] += 1
                    same = counterfactual(
                        v, plan[s, int(v["t"])], arm, specs, d[s][0], rates[s], rule, hi
                    )
                    checkrow = {**same, "arm": "brake_bank", "mode": m}
                    inspect(checkrow, specs[s], raw[s][0], d[s], {})
                    peak(checkrow, *d[s])
                    quote_check(
                        checkrow,
                        arm,
                        rule.bar,
                        rule.fee / 10000,
                        float(specs[s]["tickSz"]),
                        d[s][0],
                        rates[s],
                    )
                n0 = float(v["net"])
                n1 = float(same["net"])
                change = n1 - n0
                fixed += change
                if n0 < 0:
                    saved += change
                else:
                    lost += change
                if n1 < min(n0, 0) - 1e-8:
                    cnt["deeper"] += 1
                if float(v["peak"]) > 1e-8 and n0 < -1e-8 and n1 >= -1e-8:
                    cnt["rescued"] += 1
                if n0 >= 0 and n1 < -1e-8:
                    cnt["turned"] += 1
                if int(v["profit"]) and not int(same["profit"]):
                    cnt["missed_half"] += 1
                if int(same["profit"]) and n1 < float(same["half_net"]) - 1e-8:
                    cnt["fixed_short"] += 1
                if same["action"]:
                    cnt["interventions"] += 1
                else:
                    close(n0, n1)
                if same["quotes"] != "[]" or not q or q["lots"] != v["lots"]:
                    tabs["details"].append(
                        h
                        | {
                            "s": s,
                            "market": v["m"],
                            "t": v["t"],
                            "start": v["start"],
                            "side": v["side"],
                            "base_net": n0,
                            "fixed_net": n1,
                            "diff": change,
                            "base_exit": v["tag"],
                            "new_exit": same["tag"],
                            "base_peak": v["peak"],
                            "new_peak": same["peak"],
                            "base_part": v["part"],
                            "part": same["part"],
                            "paid": same["half_net"],
                            "action": same["action"],
                            "executed": same["executed"],
                            "quotes": same["quotes"],
                            "base_lots": v["lots"],
                            "live_lots": q["lots"] if q else 0,
                            "live_net": q["net"] if q else 0,
                            "kind": "held" if q else "lost",
                        }
                    )
            for key2 in sorted(set(actual) - set(ref)):
                v = actual[key2]
                tabs["details"].append(
                    h
                    | {
                        "s": v["s"],
                        "market": v["m"],
                        "t": v["t"],
                        "start": v["start"],
                        "side": v["side"],
                        "live_net": v["net"],
                        "live_lots": v["lots"],
                        "kind": "added",
                    }
                )
            close(lost + saved, fixed)
            miss = sum(
                int(z["profit"]) and float(z["net"]) < float(z["half_net"]) - 1e-8
                for z in trades[k]
            )
            focus = major(pool, w, m) or (
                pool in ("side23", "side24") and m in ("base", "stress")
            )
            gate = (
                float(r["net"]) > 0
                and float(r["change_net"]) > 1e-8
                and float(r["change_worst"]) >= -1e-8
                and float(r["change_dd"]) <= 1e-8
                and float(r["change_back"]) <= 1e-8
                and int(r["positive_loss"]) <= int(b["positive_loss"])
                and not any(
                    map(
                        int,
                        (
                            miss,
                            r["over"],
                            r["partial_loss"],
                            stats["new_losses"],
                            stats["worse"],
                            cnt["deeper"],
                            cnt["fixed_short"],
                        ),
                    )
                )
            )
            tabs["review"].append(
                {
                    **r,
                    **stats,
                    "blocked": blocked,
                    "fixed": fixed,
                    "other": float(r["change_net"]) - fixed,
                    "on_loss": saved,
                    "on_win": lost,
                    **{
                        n: cnt[n]
                        for n in (
                            "rerun",
                            "rescued",
                            "turned",
                            "deeper",
                            "missed_half",
                            "fixed_short",
                            "interventions",
                        )
                    },
                    "miss": miss,
                    "major": int(focus),
                    "pass": int(gate),
                }
            )
        print(pool, w, m, flush=True)


def main(parent, folder, study, books, dest):
    check()
    dest.mkdir()
    tables = [group(books, k) for k in ("accounts", "trades", "decisions", "pairs")]
    windows = group(study, "windows")
    signals = group(study, "signals")
    tabs = defaultdict(list)
    jobs = sorted({m + "_" + book if "minute" in m else p for p, _, m, book in windows})
    for job in jobs:
        trial(parent, folder, job, windows, signals, tabs, *tables)
    require(len(tabs["review"]) == 1353)
    for name, rows in tabs.items():
        fields = list(dict.fromkeys(k for r in rows for k in r))
        export(
            dest / (name + ".csv"), [{k: r.get(k, "") for k in fields} for r in rows]
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
