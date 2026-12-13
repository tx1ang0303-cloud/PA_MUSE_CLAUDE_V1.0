"""Independent valuation and account-limit checks from minute bars, receipts and lot sizes."""

import math
from collections import defaultdict
from itertools import groupby

import numpy as np

from account import day
from chain_inputs import END, START
from edge_study import flows
from paper_size import profile
from safety import group
from stage_verify import path
from verify_minute import require, same
from window_verify import amounts


def verify_positions(
    fills, entries, tape, periods, bp, records, *, bounds=(START, END)
):
    journal = defaultdict(float)
    for r in records:
        journal[r["key"], r["time"]] += r["change"]
    # Rebuild the booked balance by subtracting open liquidation value from NAV.
    pos = []
    changes = []
    back = []
    for trade in fills:
        k, s = trade["key"], trade["symbol"]
        e = flows(entries[k])
        a, f = tape.prices(periods[k], s)
        q = trade["qty"] * float(tape.meta[s]["ctVal"])
        mark, _ = path(dict(e, qty=q, net=e["net_r"] * trade["risk"]), a, f, 1)
        i, j = a[:, 0].searchsorted([e["entry_time"], e["exit_end"]])
        m = a[i:j]
        left = (
            np.where(m[:, 0] >= e["first"], 0.5, 1.0) if e["first"] else np.ones(j - i)
        )
        close = m[:, 4].copy()
        close[-1] = e["final_px"]
        mark -= (
            q * (bp - 7) / 10000 * (e["entry"] + (1 - left) * e["half"] + left * close)
        )
        if trade["market"] == "stock":
            # Keep the adverse reference path for signal timing. Revalue actual
            # executions and cash independently, including the first partial sale.
            filled = flows(trade)
            d = e["side"]
            entry_diff = filled["entry"] - e["entry"]
            mark -= q * (d + bp / 10000) * entry_diff
            mark += q * (d - bp / 10000) * (1 - left) * (filled["half"] - e["half"])
            mark[-1] += (
                q * (d - bp / 10000) * left[-1] * (filled["final_px"] - e["final_px"])
            )
            e = filled
        same(mark[-1], trade["net"])
        left[-1] = 0
        cash = mark - left * q * (e["side"] * (close - e["entry"]) - close * bp / 10000)
        stamps = m[:, 0].astype(np.int64) + 60
        if records:
            expected = np.diff(cash, prepend=0.0)
            actual = np.array([journal.pop((k, t), 0.0) for t in stamps])
            require(
                np.isfinite(expected).all() and np.max(np.abs(expected - actual)) < 1e-8
            )
        peak = max(0.0, float(mark.max()))
        back.append(
            dict(
                key=k,
                peak=peak,
                net=float(mark[-1]),
                giveback=peak - float(mark[-1]),
                first=e["first"] if not trade["trim"] else 0,
                trim=trade["trim"],
            )
        )
        pos.append(stamps)
        changes.append(np.diff(mark, prepend=0.0))
    require(not journal)
    t, idx = np.unique(np.concatenate([np.array(bounds), *pos]), return_inverse=True)
    values = (
        500
        + np.bincount(
            idx.ravel(), weights=np.concatenate([np.array([0.0, 0.0]), *changes])
        ).cumsum()
    )
    peak = np.maximum.accumulate(values)
    same(values[-1], 500 + sum(e["net"] for e in fills))
    return (
        t,
        values,
        back,
        dict(
            dd=float(np.max(1 - values / peak)),
            dd_cash=float(max(peak - values)),
            nav_high=float(max(values)),
            nav_min=float(min(values)),
            positive_to_loss=sum(b["peak"] > 1e-8 and b["net"] < 0 for b in back),
        ),
    )


def validate(trades, orders, history, budget, records, plans, meta, policy):
    sizing = profile(budget)
    changes = defaultdict(float)
    for r in records:
        changes[r["time"]] += r["change"]
    if not records:
        for e in trades:
            changes[e["exit_end"]] += e["net"]
    cash = high = opening = 500.0
    prev_day = None
    locked = False
    levels = {r["time"]: r for r in budget.rows}
    cashbook = {r["time"]: r for r in budget.values}
    require(len(cashbook) == len(budget.values) and set(changes) <= cashbook.keys())
    placed = {t: list(b) for t, b in groupby(orders, key=lambda r: r["signal"])}
    require(set(placed) <= levels.keys())
    until = {h["key"]: h["until"] for h in history}
    maximum = 0.0
    active = {}
    max_risk = 0.0
    breaches = 0
    dd = 0.0
    for t in sorted(set(cashbook) | set(levels)):
        if prev_day != day(t):
            prev_day = day(t)
            opening = cash
            locked = False
        cash += changes[t]
        high = max(high, cash)
        dd = max(dd, high - cash)
        if cash <= opening * 0.9925:
            locked = True
        floor = None
        if policy in ("protect", "floor"):
            floor = 493.75 if high < 502.5 else (high + 500) / 2
            if t in cashbook and cash < floor - 1e-8:
                breaches += 1
        for row in (cashbook.get(t), levels.get(t)):
            if row is None:
                continue
            same(cash, row["cash"])
            same(high, row["peak"])
            if floor is None:
                require(row["floor"] is None)
            else:
                same(floor, row["floor"])
        if t not in levels:
            continue
        require(not locked)
        level = levels[t]
        active = {k: v for k, v in active.items() if until[k] > t}
        require(len(active) == level["occupied"])
        risk = sum(x[0] for x in active.values())
        same(risk, level["risk"])
        line = min(0.0125 * cash, cash - floor) if floor is not None else 0.0125 * cash
        mult = (
            1
            if policy in ("fixed", "floor")
            else (0.25 if high - cash >= 2.5 else 0.5 if high - cash >= 1.25 else 1)
        )
        same(level["fraction"], mult)
        prev = risk
        for r in placed.get(t, []):
            p = plans[r["key"]]
            same(cash, r["capital"])
            margin, planned, small, large = amounts(r, p, meta[p.symbol])
            require(max(planned, small, large) <= cash * mult * sizing.single + 1e-8)
            require(
                large <= level["per_slot"] + 1e-8
                and margin <= cash * sizing.nominal + 1e-8
            )
            active[p.key] = (large, margin, group(p.symbol))
            maximum = max(maximum, large / cash)
            risk += large
        require(len({v[2] for v in active.values()}) == len(active) <= 5)
        require(risk <= max(line, prev) + 1e-8)
        if t in placed:
            require(sum(v[1] for v in active.values()) <= 0.90 * cash + 1e-8)
            max_risk = max(max_risk, risk / cash)
    same(cash, 500 + math.fsum(r["net"] for r in trades))
    same(cash, budget.cash)
    return dict(
        max_single=maximum,
        max_total=max_risk,
        cash_high=high,
        cash_dd=dd,
        back=high - cash,
        breaches=breaches,
    )


def resample(series):
    n = len(series)
    rng = np.random.default_rng(2701)
    starts = rng.integers(0, n - 3, size=(10000, (n + 3) // 4))
    idx = (starts[:, :, None] + np.arange(4)).reshape(10000, -1)[:, :n]
    pnl = series[idx].sum(axis=1)
    return dict(
        lower=float(np.quantile(pnl, 0.025)),
        upper=float(np.quantile(pnl, 0.975)),
        positive=float((pnl > 0).mean()),
        weeks=n,
    )
