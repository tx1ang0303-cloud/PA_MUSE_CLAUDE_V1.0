"""Offline paired PA44 controls and earlier protection, with fixed and recomputed lots."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from math import fsum
from pathlib import Path

from analog_study import account
from attempt_pool import SPAN
from attempt_run import inventory
from chain_check import verify_positions
from chain_study import iso
from compare import export, loadcsv
from mid_guard import MODES
from protect_study import FEES, SAMPLES, group, matched, one
from recent_replay import interval
from signal_inputs import collection, scoped
from signal_study import fixed_periods, impact, shared_limit
from verify_minute import require, same
from wave_pool import calendar

SETS = ("reference", "blend", "child_limited")
TRIALS = ("base", "runner_cap", *MODES)
FLAGS = ("quarter", "lock", "failure", "market_exit", "moved", "green_at", "retrace")


def restricted(db, seq, ceilings):
    if not ceilings:
        return db
    alt = copy(db)
    ans = {}
    for p in seq:
        size = db.caps[p.key]
        for cap in ceilings:
            size = shared_limit(p, size, cap.get(p.key))
        ans[p.key] = size
    alt.caps = ans
    return alt


def horizon(idx, start, fills, v, tape, db):
    dates = calendar("all")[1:] + [SPAN[1]]
    end = dates[min(len(dates) - 1, dates.index(start) + 3)]
    active = [x for x in fills if x["entry_time"] < end]
    clock, nav, *_ = verify_positions(
        active, v.entries, tape, db.series, 14, [], bounds=(start, SPAN[1])
    )
    return list(fixed_periods(idx, start, fills, clock, nav))


class Batch:
    def __init__(self, idx, bounds, book, prior):
        self.idx = idx
        self.bounds = bounds
        self.book = book
        self.prior = prior
        self.periods = []
        self.details = []
        self.orders = []

    def __call__(self, db, tape, v, fee, start):
        idx = self.idx
        family, trial = idx["variant"], idx["trial"]
        book = self.book
        base = (family, "base", fee, start)
        control = (family, "runner_cap", fee, start)
        tag = (family, trial, fee, start)
        ceilings = []
        if trial == "runner_cap":
            ceilings.append(book[base][0])
        if family == "child_limited" and trial in ("base", "runner_cap"):
            ceilings.append(book["reference", trial, fee, start][0])
        if trial in MODES:
            ceilings.append(book[control][0])
        current = restricted(db, [p for p in v.seq if p.end >= start], ceilings)
        result = account(current, tape, v, fee, start)
        fills, orders, _history, counts, money, _cash = result
        reservation = {x["key"]: (x["signal"], x["margin"], x["qty"]) for x in orders}
        nets = {x["key"]: x["net"] for x in fills}
        require(len(reservation) == len(orders) and len(nets) == len(fills))
        for cap in ceilings:
            for k, (stamp, amount, qty) in reservation.items():
                t, m, q = cap[k]
                require(t == stamp and amount <= m and qty <= q)
        if trial not in MODES:
            book[tag] = reservation, nets
            expected = self.prior[family, trial, fee, iso(start)]
            for name, value in (
                ("net", fsum(nets.values())),
                ("n", len(nets)),
                ("slots", counts["peak_slots"]),
                ("back", money["back"]),
                ("max_single", money["max_single"]),
                ("max_total", money["max_total"]),
            ):
                same(expected[name], value)
        ref = book[base if trial == "base" else control][1]
        require(nets.keys() <= ref.keys())
        self.details.append(
            {
                "worse": impact(ref, nets),
                "delta": fsum(nets.values()) - fsum(ref.values()),
                "skipped": len(ref) - len(nets),
                "stock": sum(x["market"] == "stock" for x in fills),
            }
        )
        if start == self.bounds[0]:
            self.orders.extend(
                dict(**idx, key=k, signal=t, amount=m, qty=q)
                for k, (t, m, q) in reservation.items()
            )
        elif fee == 14 and idx["sample"] == "all" and trial != "base":
            self.periods.extend(horizon(idx, start, fills, v, tape, db))
        return result


def run(src, control, dest, sample):
    root = dest / sample
    root.mkdir()
    prior = {
        (r["variant"], r["trial"], int(r["fee"]), r["start"]): r
        for r in loadcsv(control / sample / "starts.csv")
    }
    book = {}
    accounts, states, periods, trades, pairs, orders, weeks, proposals, events = [
        [] for _ in range(9)
    ]
    with collection(src, sample) as (tape, db, bounds, starts):

        @lru_cache(None)
        def scenario(k, trial):
            event = one(tape, db, k, "runner" if trial == "runner_cap" else trial)
            if trial in MODES:
                before = scenario(k, "runner_cap")
                require(event["exit_end"] <= before["exit_end"])
                for key in (
                    "entry",
                    "entry_time",
                    "initial_stop",
                    "target",
                    "half",
                    "unit",
                ):
                    same(before[key], event[key])
                for t, old, new, mark, level, funding, reserve in event["decisions"]:
                    proposals.append(
                        {
                            "sample": sample,
                            "key": k,
                            "trial": trial,
                            "time": t,
                            "old": old,
                            "new": new,
                            "mark": mark,
                            "level": level,
                            "paid": funding,
                            "reserve": reserve,
                        }
                    )
            events.append(
                dict(
                    sample=sample,
                    key=k,
                    trial=trial,
                    **{
                        f: event.get(f, 0)
                        for f in (
                            *FLAGS,
                            "entry_time",
                            "entry",
                            "exit_end",
                            "first",
                            "trim",
                            "final_px",
                            "stop",
                            "side",
                            "flat_at",
                            "runner_at",
                            "trim_px",
                            "reason",
                            "gross_r",
                            "cost_r",
                            "carry_r",
                            "net_r",
                        )
                    },
                )
            )
            return event

        for family in SETS:
            baseline = scoped(db, family)
            for fee in FEES:
                for trial in TRIALS:
                    idx = {
                        "sample": sample,
                        "variant": family,
                        "trial": trial,
                        "fee": fee,
                    }
                    batch = Batch(idx, bounds, book, prior)
                    v = copy(baseline)
                    if trial != "base":
                        v.entries = {k: scenario(k, trial) for k in baseline.entries}
                    row, w, ts, ss, _, _ = group(
                        tape, db, v, fee, bounds, starts, "base", {}, run_account=batch
                    )
                    if trial == "base":
                        continue
                    if trial == "runner_cap":
                        old_week, old_trades = w, ts
                    else:
                        pairs.extend(
                            dict(**idx, **x)
                            for x in matched(tape, db, v, old_trades, fee, bounds)
                        )
                    diff = interval(w - old_week)
                    accounts.append(
                        dict(
                            **idx,
                            **row,
                            paired_lower=diff["lower"],
                            paired_upper=diff["upper"],
                            worse=batch.details[0]["worse"],
                            delta=batch.details[0]["delta"],
                        )
                    )
                    periods.extend(batch.periods)
                    orders.extend(batch.orders)
                    for x, y in zip(ss, batch.details, strict=True):
                        x.pop("expanded")
                        states.append(dict(**idx, **x, **y))
                    for x in ts:
                        e = v.entries[x["key"]]
                        trades.append(
                            dict(**idx, **x, **{f: e.get(f, 0) for f in FLAGS})
                        )
                    if fee == 14:
                        weeks.extend(
                            dict(**idx, i=i, net=net) for i, net in enumerate(w)
                        )
                print(sample, family, fee, "checked", flush=True)
    for name, rows in {
        "accounts": accounts,
        "starts": states,
        "periods": periods,
        "trades": trades,
        "matched": pairs,
        "orders": orders,
        "weeks": weeks,
        "proposals": proposals,
        "events": events,
    }.items():
        if rows:
            export(root / (name + ".csv"), rows)


def study(src, control, dest):
    path = Path(__file__).with_name("mid_protocol.json")
    require(
        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "b6386f5d84f80b9447d8f38f74cd00663ed156adc33d3f1f26d4de23b076fa61"
    )
    note = path.with_name("mid_addendum.json")
    require(
        hashlib.sha256(note.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "9ef28700e0aa64658c81d948c25152ca367a6309747251780e714c08f65c3407"
    )
    dest.mkdir()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(run, src, control, dest, s) for s in SAMPLES]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit("mid_study.py SOURCE PA44 NEW_DEST [EXPECTED]")
    study(*map(Path, sys.argv[1:4]))
    if len(sys.argv) == 5:
        require(inventory(Path(sys.argv[3])) == inventory(Path(sys.argv[4])))
        print("Identical replay")
