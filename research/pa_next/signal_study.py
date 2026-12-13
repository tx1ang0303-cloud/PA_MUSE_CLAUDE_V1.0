"""Signal and budget study. One shared paper ledger per scenario, never a broker call."""

import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from math import fsum
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from account import amounts
from attempt_pool import SPAN
from attempt_run import inventory
from chain_cash import Journal
from chain_check import validate, verify_positions
from chain_study import FloorBudget, cost, iso
from compare import export, loadcsv
from edge_budget import shock_rate
from entry_study import FEES
from protect_study import SAMPLES, cap_request, group, one
from recent_replay import interval
from session_setup import WINDOWS
from signal_inputs import VARIANTS, collection, scoped
from verify_minute import require, same
from wave_pool import calendar
from window_account import run


class Fifth(FloorBudget):
    """One intent can consume at most one fifth of currently uncommitted stress room."""

    def restrict(self, now, block, held, limits, cash):
        caps = super().restrict(now, block, held, limits, cash)
        level = self.rows[-1]
        level["per_slot"] = min(level["per_slot"], level["headroom"] / 5)
        return {
            p.key: min(caps[p.key], level["per_slot"] / shock_rate(p, 0.02))
            for p in block
        }


def impact(before, after):
    return sum(
        value < min(0.0, before.get(k, 0.0)) - 1e-8 for k, value in after.items()
    )


def shared_limit(plan, variant_cap, prior):
    # Missing permission in either reference cannot be restored by the other.
    if variant_cap == 0:
        return 0.0
    return cap_request(plan, variant_cap, prior)


def fixed_periods(idx, start, fills, clock, nav):
    """Fresh accounts, marked at the closing minute. Keep incomplete coverage explicit."""
    dates = calendar("all")[1:] + [SPAN[1]]
    i = dates.index(start)
    for months in (1, 3):
        if i + months >= len(dates):
            continue
        finish = dates[i + months]
        v = nav[clock <= finish]
        change = float(v[-1] - 500)
        active = [x for x in fills if x["entry_time"] < finish]
        live = sum(x["exit_end"] > finish for x in active)
        if not live:
            same(change, fsum(x["net"] for x in active))
        days_missing = (
            finish
            - start
            - sum(
                max(0, min(finish, WINDOWS[k][1]) - max(start, WINDOWS[k][0]))
                for k in ("new", "past", "middle", "late")
            )
        ) // 86400
        yield dict(
            **idx,
            start=iso(start),
            end=iso(finish),
            months=months,
            days_missing=days_missing,
            n=len(active),
            stock=sum(x["market"] == "stock" for x in active),
            open_count=live,
            net=change,
            pct=change / 5,
            dd=float(np.max(np.maximum.accumulate(v) - v)),
        )


class Audit:
    def __init__(self, idx, first, control):
        self.idx = idx
        self.first = first
        self.control = control
        self.audit = []
        self.plans = []
        self.periods = []
        self.spread = idx["variant"].startswith("reserve_")

    def __call__(self, db, tape, v, fee, start):
        budget = Fifth() if self.spread else FloorBudget()
        journal = Journal(tape, db.series, fee)
        seq = [p for p in v.seq if p.end >= start]
        limits_before = db.caps
        key = (fee, start, self.idx["trial"])
        if self.idx["variant"] == "child_limited":
            reserved = self.control["orders", key]
            limits_before = {
                p.key: shared_limit(p, db.caps[p.key], reserved.get(p.key)) for p in seq
            }
        seen = {}
        detailed = fee == 14 and start == self.first

        def trace(now, block, held, capital, limits):
            level = budget.rows[-1]
            if detailed:
                for p in block:
                    seen[p.key] = (level, limits[p.key])
            if self.spread:
                for p in block:
                    require(
                        shock_rate(p, 0.02) * limits[p.key]
                        <= level["headroom"] / 5 + 1e-8
                    )

        fills, orders, history, counts = run(
            seq,
            tape.meta,
            limits_before,
            db.guards,
            v.pending,
            cost(v.entries, fee),
            shock=True,
            budget=budget,
            journal=journal,
            observe=trace,
        )
        check = validate(
            fills,
            orders,
            history,
            budget,
            journal.entries,
            db.plans,
            tape.meta,
            "floor",
        )
        require(
            counts["peak_slots"] <= 5
            and not counts.get("pending_across_batches", 0)
            and check["max_single"] <= 0.00250001
            and check["max_total"] <= 0.01250001
        )
        if self.spread:
            room = {r["time"]: r["headroom"] for r in budget.rows}
            for order in orders:
                stress = order["margin"] * shock_rate(db.plans[order["key"]], 0.02)
                require(stress <= room[order["signal"]] / 5 + 1e-8)
        nets = {x["key"]: x["net"] for x in fills}
        if self.idx["sample"] == "all" and fee == 14 and start != self.first:
            clock, values, _, _ = verify_positions(
                fills,
                v.entries,
                tape,
                db.series,
                fee,
                journal.entries,
                bounds=(start, SPAN[1]),
            )
            self.periods.extend(fixed_periods(self.idx, start, fills, clock, values))
        require(len(nets) == len(fills))
        k = fee, start, self.idx["trial"]
        if self.idx["variant"] == "reference":
            self.control[k] = nets
            self.control["orders", key] = {
                x["key"]: (x["signal"], x["margin"], x["qty"]) for x in orders
            }
        if self.idx["variant"] == "child_limited":
            for order in orders:
                stamp, amount, qty = reserved[order["key"]]
                require(
                    order["signal"] == stamp
                    and order["margin"] <= amount
                    and order["qty"] <= qty
                )
        original = self.control[k]
        self.audit.append(
            {
                "versus_old": impact(original, nets),
                "new_loss": sum(k not in original and z < 0 for k, z in nets.items()),
                "common": len(original.keys() & nets.keys()),
                "delta": fsum(nets.values()) - fsum(original.values()),
                "stock": sum(y["market"] == "stock" for y in fills),
                "stock_net": fsum(y["net"] for y in fills if y["market"] == "stock"),
            }
        )
        if detailed:
            status = {x["key"]: x["result"] for x in history}
            for p in seq:
                symbol = p.symbol
                spec = tape.meta[symbol]
                need = 2 * float(spec["minSz"]) * float(spec["ctVal"]) * p.entry * 1.001
                state, limit = seen.get(p.key, ({}, 0.0))
                reason = status.get(p.key)
                if not reason:
                    if not state:
                        reason = "daily"
                    elif not limits_before[p.key]:
                        reason = "no_reference"
                    elif not amounts(p, spec, state["cash"], notional=limit):
                        reason = "too_small"
                    else:
                        reason = "portfolio"
                self.plans.append(
                    dict(
                        **self.idx,
                        key=p.key,
                        parent=db.table[p.key]["parent"],
                        signal=p.end,
                        market=p.market,
                        symbol=symbol,
                        source="direct"
                        if p.key == db.table[p.key]["parent"]
                        else "bounce",
                        status=reason,
                        cash=state.get("cash"),
                        floor=state.get("floor"),
                        stress_room=state.get("headroom"),
                        occupied=state.get("occupied"),
                        cap=limit,
                        min_amount=need,
                        reserved=int(p.key in status),
                        trigger=int(p.key in v.entries),
                        filled=int(p.key in nets),
                        net=nets.get(p.key),
                    )
                )
        return fills, orders, history, counts, check, journal.entries


def execute(folder, dest, sample):
    out = dest / sample
    out.mkdir()
    ref = {
        (int(x["fee"]), x["trial"], x["start"]): x
        for x in loadcsv(folder / "pa43/starts.csv")
        if x["sample"] == sample
    }
    funded, paths, states, plans, all_fills, week = [], [], [], [], [], []
    control = {}
    periods = []
    anchor = {}
    with collection(folder, sample) as (tape, db, bounds, starts):
        export(out / "screen.csv", db.screen)
        export(
            out / "eligible.csv",
            [
                {
                    "key": r["key"],
                    "market": r["market"],
                    "symbol": r["symbol"],
                    "signal": r["end"],
                    "parent": r["parent"],
                    "reversal": r.get("reversal", ""),
                    "type": "direct" if r["key"] == r["parent"] else "bounce",
                    "trigger": int(r["key"] in db.events["bounce"]),
                }
                for r in sorted(
                    db.table.values(), key=lambda x: (int(x["end"]), x["key"])
                )
            ],
        )

        @lru_cache(None)
        def runner(k):
            return one(tape, db, k, "runner")

        for variant in VARIANTS:
            reference = {}
            base = scoped(db, variant)
            for trial in ("base", "runner_cap"):
                v = SimpleNamespace(**vars(base))
                if trial == "runner_cap":
                    v.entries = {k: runner(k) for k in base.entries}
                for fee in FEES:
                    idx = {
                        "sample": sample,
                        "variant": variant,
                        "trial": trial,
                        "fee": fee,
                    }
                    audit = Audit(idx, bounds[0], control)
                    row, w, trades, roll, clock, nav = group(
                        tape,
                        db,
                        v,
                        fee,
                        bounds,
                        starts,
                        trial,
                        reference,
                        run_account=audit,
                    )
                    if variant == "reference":
                        anchor[trial, fee] = w
                        for x in roll:
                            b = ref[fee, trial, x["start"]]
                            for f in (
                                "n",
                                "net",
                                "slots",
                                "wins",
                                "max_single",
                                "max_total",
                                "back",
                                "expanded",
                            ):
                                same(x[f], b[f])
                    for x, y in zip(roll, audit.audit, strict=True):
                        states.append(dict(**idx, **x, **y))
                    a = interval(w - anchor[trial, fee])
                    funded.append(
                        dict(
                            **idx,
                            **row,
                            signals=len(v.seq),
                            stock_plans=sum(p.market == "stock" for p in v.seq),
                            delta=audit.audit[0]["delta"],
                            worse=audit.audit[0]["versus_old"],
                            new_loss=audit.audit[0]["new_loss"],
                            paired_lower=a["lower"],
                            paired_upper=a["upper"],
                        )
                    )
                    all_fills.extend(dict(**idx, **x) for x in trades)
                    plans.extend(audit.plans)
                    periods.extend(audit.periods)
                    if fee == 14:
                        paths.extend(
                            dict(**idx, time=int(t), nav=value)
                            for t, value in zip(clock, nav, strict=True)
                        )
                        week.extend(
                            dict(**idx, i=i, net=value) for i, value in enumerate(w)
                        )
            print(sample, variant, "checked", flush=True)
    if sample == "all":
        require(len(periods) == 2 * len(VARIANTS) * (58 + 56))
        export(out / "periods.csv", periods)
    for name, rows in (
        ("accounts", funded),
        ("starts", states),
        ("plans", plans),
        ("trades", all_fills),
        ("weeks", week),
        ("paths", paths),
    ):
        export(out / (name + ".csv"), rows)


def study(src, dest):
    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("signal_child.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "741e282b576f6a024eab4a9ea79960f2ab96f98b5b9530055ff7db56d7c2c24b"
    )
    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("signal_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "c449ce5941e53461d4e6ffe5ccacc3e04f2c5f5281e99dbdd1e8336bc25cd35d"
    )
    dest.mkdir()
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(execute, src, dest, n) for n in SAMPLES]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("signal_study.py INPUT NEW_DEST [REFERENCE]")
    src, dest = map(Path, sys.argv[1:3])
    study(src, dest)
    if len(sys.argv) == 4:
        require(inventory(dest) == inventory(Path(sys.argv[3])))
        print("Replication matched")
