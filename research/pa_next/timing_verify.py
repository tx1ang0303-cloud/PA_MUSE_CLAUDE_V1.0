"""Reconstruct decisions separately and reconcile each account back to its cash journal."""

import json
import math
from collections import Counter
from dataclasses import replace
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive import utc
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import validate, verify_positions
from chain_study import FloorBudget, cost, load
from compare import loadcsv
from entry_audit import sample
from entry_sources import END, START
from timing import POLICIES
from timing_bank import prepared
from verify_minute import require, same
from window_account import run
from window_costs import concentration


def dec(x):
    return D(str(x))


def estimate(p, price):
    d = p.side
    entry = price * (1 + d * D(".0005"))
    stop = dec(p.stop) - d * D(".001") * price
    risk = d * (price - stop) + D(".0014") * (price + stop)
    values = [
        d * (target - entry) - (entry + target) * fee / 10000
        for fee in (14, 7, 19)
        for target in map(dec, (p.partial, p.target))
    ]
    grade = 0
    if risk > 0 and 2 * values[0] >= risk and min(values[:2]) > 0:
        grade = int(sum(min(v / risk, 2) * 50 for v in values[:2]))
    return grade, values


def rebuild(p, anchor, m, tick):
    assert_start = p.end - 900
    require(
        p.known_at == p.decision_time == p.end
        and p.gate
        and p.expiry == p.end + 900
        and list(m[:, 0]) == list(range(assert_start, p.end, 60))
        and anchor[0] == p.extreme_end
        and anchor[0] < p.end
    )
    d = p.side
    high, low = max(map(dec, m[-5:, 2])), min(map(dec, m[-5:, 3]))
    prev = max(map(dec, m[5:10, 2])) + min(map(dec, m[5:10, 3]))
    o, c = map(dec, (m[-5, 1], m[-1, 4]))
    ao, ah, al, ac = map(dec, anchor[1:5])
    valid = bool(anchor[5] > 0 and min(m[:, 5]) > 0)
    if d == 1:
        impulse = ac > ao and 2 * ac >= ah + al
        micro = c > o and 2 * c >= high + low and c > dec(m[9, 4]) and 2 * c > prev
    else:
        impulse = ac < ao and 2 * ac <= ah + al
        micro = c < o and 2 * c <= high + low and c < dec(m[9, 4]) and 2 * c < prev
    result = dict(focus=p, hybrid=p)
    score, old = estimate(p, dec(p.entry))
    five = 0
    if valid and impulse and micro:
        result["filter"] = p
        for n, key in [(15, "fifteen"), (5, "five")]:
            if d > 0:
                price = (math.ceil(dec(max(m[-n:, 2])) / tick) + 1) * tick
            else:
                price = (math.floor(dec(min(m[-n:, 3])) / tick) - 1) * tick
            if d * (price - dec(p.entry)) > 0:
                continue
            ratio = d * (price - dec(p.stop)) / (price + dec(p.stop))
            friction = price * D(".0005") + (
                price * (1 + d * D(".0005")) + dec(p.partial)
            ) * D(".0019")
            grade, values = estimate(p, price)
            if (
                ratio < D(".0042")
                or d * (dec(p.partial) - price) < 4 * friction
                or not grade
            ):
                continue
            result[key] = replace(p, entry=float(price))
            if n == 5:
                five = grade
                if grade > score and all(
                    b > a > 0 for a, b in zip(old, values, strict=True)
                ):
                    result["hybrid"] = result[key]
    return result, [int(valid), int(impulse), int(micro), score, five]


def verify_path(q, tick, future, item, event, counts):
    d = q.side
    ticks = [r for r in future if r[5] > 0]
    touches = [r for r in ticks if (r[2] >= q.entry if d == 1 else r[3] <= q.entry)]
    t = int(touches[0][0]) if touches else 0
    stop = next(
        (
            int(b[0])
            for b in ticks
            if (b[0] <= t or not t) and (b[3] <= q.stop if d == 1 else b[2] >= q.stop)
        ),
        0,
    )
    require(
        item.hit == t
        and item.release == (t + 60 if t else q.expiry)
        and item.adverse == stop
    )
    counts["signals"] += 1
    if not t:
        require(item.reason == "expired" and event is None)
        return
    counts["touch"] += 1
    require(item.reason == "trigger" and q.end <= t < q.expiry)
    # The original fill guard multiplies in binary floating point before rounding.
    cap = dec(q.entry * (1 + d * 0.0005)) / tick
    px = tick * cap.to_integral_value(rounding=ROUND_FLOOR if d > 0 else ROUND_CEILING)
    if d * (dec(touches[0][1]) - px) > 0:
        counts["gap"] += 1
        require(event is None)
        return
    require(
        event is not None
        and event["entry_time"] == t
        and dec(event["entry"]) == px
        and event["initial_stop"] == q.stop
        and event["target"] == q.target
        and event["half"] == q.partial
        and t < event["exit_end"]
        and d * (event["stop"] - q.stop) >= 0
    )
    counts["path"] += 1
    if stop:
        counts["prior" if stop < t else "same_bar"] += 1


def split_effect(folder, meta, events, policy):
    def trades(mode):
        return {r["key"]: r for r in loadcsv(folder / f"{mode}_14_0_trades.csv")}

    base, test = trades("focus"), trades(policy)

    def pnl(f, k):
        v = events[f][k]
        return v["unit"] * (v["net_r"] - v["cost_r"])

    def size(r):
        return float(r["qty"]) * float(meta[r["symbol"]]["ctVal"])

    for name, table in [("focus", base), (policy, test)]:
        for k, r in table.items():
            same(size(r) * pnl(name, k), r["net"])
    shared = sorted(base.keys() & test.keys())
    paths = math.fsum(
        size(base[k]) * (pnl(policy, k) - pnl("focus", k)) for k in shared
    )
    sizing = math.fsum((size(test[k]) - size(base[k])) * pnl(policy, k) for k in shared)
    added = math.fsum(float(test[k]["net"]) for k in sorted(test.keys() - base.keys()))
    omitted = math.fsum(
        float(base[k]["net"]) for k in sorted(base.keys() - test.keys())
    )
    delta = math.fsum(float(r["net"]) for r in test.values()) - math.fsum(
        float(r["net"]) for r in base.values()
    )
    same(paths + sizing + added - omitted, delta)
    return dict(
        shared=len(shared),
        paths=paths,
        sizing=sizing,
        added=added,
        omitted=omitted,
        delta=delta,
    )


def pause_day(tape, periods, plans, caps, guards, pending, entries, folder, policy):
    start = utc("2022-12-18") // 1000
    end = start + 32 * 3600
    rest = [p for p in plans.values() if not start <= p.end < end]
    original = [
        r
        for r in loadcsv(folder / f"{policy}_14_0_trades.csv")
        if start <= int(r["signal"]) < end
    ]
    budget, journal = FloorBudget(), Journal(tape, periods, 14)
    t, d, h, c = run(
        rest,
        tape.meta,
        caps,
        guards,
        pending,
        cost(entries, 14),
        shock=True,
        budget=budget,
        journal=journal,
    )
    safety = validate(t, d, h, budget, journal.entries, plans, tape.meta, "floor")
    _, _, _, risk = verify_positions(
        t, entries, tape, periods, 14, journal.entries, bounds=(START, END)
    )
    require(c["peak_slots"] <= 5 and not safety["breaches"])
    runs = {}
    for p in plans.values():
        if start <= p.end < end and p.key in entries:
            e = entries[p.key]
            a, _ = tape.prices(periods[p.key], p.symbol)
            i, j = a[:, 0].searchsorted([e["entry_time"], e["exit_end"]])
            longest = current = 0
            for volume in a[i:j, 5]:
                current = 0 if volume else current + 1
                longest = max(current, longest)
            if longest:
                runs[p.key] = longest
    return dict(
        omitted=len(plans) - len(rest),
        removed={r["key"]: float(r["net"]) for r in original},
        zero_runs=runs,
        n=len(t),
        net=concentration(t)["net"],
        dd=risk["dd"],
        back=safety["back"],
    )


def cancel_stale(plans, pending):
    # Observe a closed minute through the structural stop. Wait another minute
    # for a hypothetical zero-fill acknowledgement. Never release capital early.
    out = dict(pending)
    for k, z in pending.items():
        p = plans[k]
        if (
            z.adverse
            and z.adverse + 120 < p.expiry
            and z.adverse + 120 <= (z.hit or p.expiry)
        ):
            out[k] = replace(z, reason="invalid", hit=0, release=p.expiry)
    return out


def stale_sensitivity(tape, periods, plans, caps, guards, pending, entries):
    budget, journal = FloorBudget(), Journal(tape, periods, 14)
    alt = cancel_stale(plans, pending)
    t, d, h, c = run(
        list(plans.values()),
        tape.meta,
        caps,
        guards,
        alt,
        cost(entries, 14),
        shock=True,
        budget=budget,
        journal=journal,
    )
    safety = validate(t, d, h, budget, journal.entries, plans, tape.meta, "floor")
    _, _, _, risk = verify_positions(
        t, entries, tape, periods, 14, journal.entries, bounds=(START, END)
    )
    dropped = [k for k, v in alt.items() if v.reason == "invalid" and k in entries]
    require(
        c["peak_slots"] <= 5
        and not safety["breaches"]
        and not set(dropped).intersection(r["key"] for r in t)
    )
    return dict(
        dropped=dropped,
        n=len(t),
        net=concentration(t)["net"],
        dd=risk["dd"],
        back=safety["back"],
    )


def review(src, bank, folder, account, q, prior, depth=None):
    result = sample(account, q, prior, depth, timing=True)
    decisions = loadcsv(account / "evidence.csv")
    require(
        (account / "evidence.csv").read_bytes()
        == (folder / "decisions.csv").read_bytes()
        == (src / "decisions.csv").read_bytes()
    )
    periods, _, _, pools = load(src, bank)
    plans, events, pending = prepared(src, bank, folder)
    seq, caps, guards = pools["focus"]
    counts = {p: Counter() for p in POLICIES}
    n = 0
    with np.load(src / "frames.npz") as z:
        panels = dict(z)
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for p, r in zip(seq, decisions, strict=True):
            k, s, y = p.key, p.symbol, periods[p.key]
            tick = dec(tape.meta[s]["tickSz"])
            require(
                k == r["key"]
                and s == r["symbol"]
                and p.end == int(r["end"])
                and p.side == int(r["side"])
            )
            a, _ = tape.prices(y, s)
            m = a[a[:, 0].searchsorted(p.end - 900) : a[:, 0].searchsorted(p.end)]
            future = a[a[:, 0].searchsorted(p.end) : a[:, 0].searchsorted(p.expiry)]
            require(list(future[:, 0]) == list(range(p.end, p.expiry, 60)))
            panel = panels[y + "_" + s]
            (anchor,) = panel[panel[:, 0] == p.extreme_end]
            choices, proof = rebuild(p, anchor, m, tick)
            require(
                proof
                == [
                    int(r[j])
                    for j in ("valid", "impulse", "micro", "score", "five_score")
                ]
            )
            n += choices["hybrid"] != p
            for mode in POLICIES:
                x = choices.get(mode)
                require(
                    plans[mode].get(k) == x
                    and (float(r[mode]) if r[mode] else None)
                    == (x.entry if x else None)
                )
                if x is not None:
                    require(pending[mode][k].cap == caps[k])
                    verify_path(
                        x,
                        tick,
                        future,
                        pending[mode][k],
                        events[mode].get(k),
                        counts[mode],
                    )
        result.update(
            paths=counts,
            upgrades=n,
            effects={
                mode: split_effect(account, tape.meta, events, mode)
                for mode in POLICIES
            },
        )
        if depth is None:
            result["stale"] = {
                mode: stale_sensitivity(
                    tape,
                    periods,
                    plans[mode],
                    caps,
                    guards,
                    pending[mode],
                    events[mode],
                )
                for mode in POLICIES
            }
            result["pause"] = {
                mode: pause_day(
                    tape,
                    periods,
                    plans[mode],
                    caps,
                    guards,
                    pending[mode],
                    events[mode],
                    account,
                    mode,
                )
                for mode in POLICIES
            }
    return result


def audit(root, view, run, late, oq, depth, first, back, past, fq, out):
    b = review(first, root / "early_bank", back, past, fq, root / "fresh")
    a = review(view, root / "bank", run, late, oq, root / "old", depth)
    passed = {p: a["gates"][p]["passed"] and b["gates"][p]["passed"] for p in POLICIES}
    swaps = {p: a["queue"][p]["screen"] and b["queue"][p]["screen"] for p in a["queue"]}
    print(a["checks"], b["checks"], passed, swaps)
    with out.open("x") as f:
        json.dump(
            dict(late=a, past=b, accepted=passed, swaps=swaps),
            f,
            indent=1,
            allow_nan=False,
        )


if __name__ == "__main__":
    import sys

    audit(*map(Path, sys.argv[1:]))
