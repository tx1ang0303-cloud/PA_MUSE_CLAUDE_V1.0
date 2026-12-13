"""Exploratory PA26: reserve against shocks, cut risk on drawdown, protect settled gains."""

import argparse
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from admit import CASES, dates, grade, selector
from balance_study import StudyTape
from compare import export, loadcsv
from edge_budget import shock_rate
from edge_study import flows
from paper_size import profile
from payoff_study import prepare
from stage_verify import path
from verify_minute import require, same
from window_account import run
from window_costs import check, concentration
from window_order import Pending
from window_verify import amounts

POLICIES = ("fixed", "scale", "protect")
BASE = 500.0
R = BASE * 0.0025


class AccountBudget:
    """Single fresh paper account. No access to future values or unsettled marks."""

    def __init__(self, policy):
        if policy not in POLICIES:
            raise ValueError("unknown policy")
        self.policy = policy
        self.peak = self.cash = BASE
        self.stamp = 0
        self.rows = []
        self.values = []

    def floor(self):
        if self.policy != "protect":
            return None
        return (
            BASE + (self.peak - BASE) / 2 if self.peak >= BASE + 2 * R else BASE - 5 * R
        )

    def settled(self, stamp, cash):
        if not math.isfinite(cash) or stamp <= self.stamp:
            raise ValueError("bad settlement")
        self.peak = max(cash, self.peak)
        self.cash = cash
        self.stamp = stamp
        self.values.append(
            dict(time=stamp, cash=cash, peak=self.peak, floor=self.floor())
        )

    def multiplier(self, fall):
        return (
            1.0 if self.policy == "fixed" or fall < R else 0.5 if fall < 2 * R else 0.25
        )

    def restrict(self, t, block, held, limits, cash):
        if (
            self.cash != cash
            or self.stamp > t
            or cash <= 0
            or not block
            or len(held) > 5
        ):
            raise ValueError("unreconciled")
        if any(x.request is None or x.owner != "system" for x in held):
            raise ValueError("simulation requires known exposures")
        open_risk = math.fsum(shock_rate(x.request.plan, 0.02) * x.margin for x in held)
        slots = min(5 - len(held), len(block))
        fall = self.peak - cash
        fraction = self.multiplier(fall)
        floor = self.floor()
        total = min(cash * 0.0125, cash - floor if floor is not None else cash * 0.0125)
        allowed = max(0.0, total - open_risk)
        each = (
            min(cash * profile(self).single * fraction, allowed / slots)
            if slots
            else 0.0
        )
        self.rows.append(
            dict(
                time=t,
                cash=cash,
                peak=self.peak,
                floor=floor,
                occupied=len(held),
                risk=open_risk,
                slots=slots,
                fraction=fraction,
                per_slot=each,
                headroom=allowed,
            )
        )
        return {p.key: min(limits[p.key], each / shock_rate(p, 0.02)) for p in block}


def independent(history, d, trades, plans, specs, policy):
    # Reconstruct realised cash by timestamp, with same-minute exits aggregated.
    pnl = defaultdict(float)
    for e in trades:
        pnl[e["exit_end"]] += e["net"]
    cash = peak = BASE
    states = {0: (cash, peak)}
    for t, amount in sorted(pnl.items()):
        cash += amount
        peak = max(cash, peak)
        states[t] = (cash, peak)
    for event in history.values:
        t = event["time"]
        x, y = states[max(i for i in states if i <= t)]
        same(event["cash"], x)
        same(event["peak"], y)
    same(cash, history.cash)
    placed = defaultdict(list)
    for r in d:
        placed[r["signal"]].append(r)
    exp = {e["key"]: e["exit_end"] for e in trades}
    busy = {}
    largest = 0.0
    for row in history.rows:
        t = row["time"]
        busy = {k: v for k, v in busy.items() if v[0] > t}
        x, y = states[max(i for i in states if i <= t)]
        require(len(busy) == row["occupied"])
        risk = sum(z[1] for z in busy.values())
        same(row["cash"], x)
        same(row["peak"], y)
        same(row["risk"], risk)
        base = x * 0.0125
        if policy == "protect":
            bottom = 493.75 if y < 502.5 else (500 + y) / 2
            same(row["floor"], bottom)
            base = min(base, x - bottom)
        mult = (
            1
            if policy == "fixed"
            else [1, 0.5, 0.25][int(y - x >= 1.25) + int(y - x >= 2.50)]
        )
        same(row["fraction"], mult)
        before = risk
        for v in placed.pop(t, []):
            k = v["key"]
            p = plans[k]
            loss = amounts(v, p, specs[p.symbol])[3]
            require(loss <= x * mult / 400 + 1e-8)
            risk += loss
            largest = max(largest, loss / x)
            busy[k] = (exp.get(k, p.expiry), loss)
        require(len(busy) <= 5 and risk <= max(base, before) + 1e-8)
    require(not placed)
    return largest


def marks(t, entries, tape, y, fee, start):
    # Rebuild per-minute liquidation marks using the resized quantities.
    length = (max([v["exit_end"] for v in t] + [start + 60]) - start) // 60
    changes = np.zeros(length)
    for row in t:
        s = row["symbol"]
        a, f = tape.prices(y, s)
        e = flows(entries[row["key"]])
        unit = row["qty"] * float(tape.meta[s]["ctVal"])
        mark, _ = path(dict(e, qty=unit, net=row["risk"] * e["net_r"]), a, f, 1.0)
        i, j = a[:, 0].searchsorted([e["entry_time"], e["exit_end"]])
        q = (
            np.where(a[i:j, 0] >= e["first"], 0.5, 1.0)
            if e["first"]
            else np.ones(j - i)
        )
        px = a[i:j, 4].copy()
        px[-1] = e["final_px"]
        mark -= unit * (fee - 7) / 10000 * (e["entry"] + q * px + (1 - q) * e["half"])
        same(mark[-1], row["net"])
        offset = (e["entry_time"] - start) // 60
        changes[offset : offset + len(mark)] += np.diff(mark, prepend=0.0)
    equity = BASE + changes.cumsum()
    same(equity[-1], BASE + sum(r["net"] for r in t))
    peaks = np.maximum.accumulate(np.maximum(equity, BASE))
    return float(np.max(1 - equity / peaks)), float(np.max(peaks - equity))


def stress(src, main, out):
    out.mkdir()
    rows = loadcsv(src / "plans.csv")
    select = selector(grade(src, rows))
    bank = json.loads((main / "events.json").read_text())
    pending = {
        r["key"]: Pending(
            r["reason"],
            int(r["release"]),
            float(r["cap"]),
            int(r["renewals"]),
            int(r["hit"]),
            int(r["adverse"]),
        )
        for r in loadcsv(main / "pending.csv")
    }
    results = {}
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for c in CASES:
            y, start, _ = dates(c)
            for pool, rule in (
                ("pooled", "reserve"),
                ("focus", "reserve"),
                ("focus", "staged"),
            ):
                seq, caps, guards = prepare(
                    [r for r in rows if select(r, c, pool)], "floor"
                )
                plans = {p.key: p for p in seq}
                for bp in (7, 14, 19):
                    entries = bank[rule]
                    events = {
                        k: dict(e, net_r=e["net_r"] - e["cost_r"] * (bp - 7) / 7)
                        for k, e in entries.items()
                        if k in plans
                    }
                    for policy in POLICIES:
                        budget = AccountBudget(policy)
                        t, d, h, cnt = run(
                            seq,
                            tape.meta,
                            caps,
                            guards,
                            pending,
                            events,
                            shock=True,
                            budget=budget,
                        )
                        check(list(map(flows, t)), d, h, tape.meta, bp)
                        maximum = independent(budget, d, t, plans, tape.meta, policy)
                        dd, loss = marks(t, entries, tape, y, bp, start)
                        name = f"{c}_{pool}_{rule}_{bp}_{policy}"
                        for suffix, table in [
                            ("reservations", d),
                            ("cash", budget.values),
                            ("limits", budget.rows),
                            (
                                "fills",
                                [
                                    dict(
                                        key=r["key"],
                                        symbol=r["symbol"],
                                        entry=r["entry_time"],
                                        exit=r["exit_end"],
                                        qty=r["qty"],
                                        net=r["net"],
                                    )
                                    for r in t
                                ],
                            ),
                        ]:
                            export(out / (name + "_" + suffix + ".csv"), table)
                        states = budget.values
                        levels = budget.rows
                        results[name] = dict(
                            **concentration(t),
                            reserved=len(d),
                            peak_slots=cnt["peak_slots"],
                            max_risk=maximum,
                            dd=dd,
                            drawdown=loss,
                            high=budget.peak - BASE,
                            back=budget.peak - budget.cash,
                            keep=budget.floor(),
                            locks=sum(
                                v["floor"] is not None and v["floor"] > BASE
                                for v in levels
                            ),
                            halted=sum(
                                v["slots"] > 0 and v["per_slot"] <= 0 for v in levels
                            ),
                            trimmed=sum(v["fraction"] < 1 for v in levels),
                            shortfall=sum(
                                v["floor"] is not None
                                and v["cash"] - v["risk"] < v["floor"] - 1e-9
                                for v in levels
                            ),
                            breach=sum(
                                v["floor"] is not None and v["cash"] < v["floor"] - 1e-9
                                for v in states
                            ),
                        )
            print(c, flush=True)
    (out / "guard.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "main", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    stress(a.src, a.main, a.out)
