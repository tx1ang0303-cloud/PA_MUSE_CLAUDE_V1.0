"""Paper system trades only. A scale-out study on frozen signals and separate stop clocks."""

import argparse
import json
from collections import defaultdict
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from pathlib import Path
from statistics import fmean

from compare import export, trial
from replay import simulate
from safety import positive
from structure import STEP, Bar, Plan
from validation import screening

FEE = 0.0007


def grid(price, tick, side):
    unit = Decimal(str(tick))
    return float(
        (Decimal(str(price)) / unit).to_integral_value(
            rounding=ROUND_CEILING if side == 1 else ROUND_FLOOR
        )
        * unit
    )


def ratchet(side, old, proposal):
    return max(old, proposal) if side == 1 else min(old, proposal)


def path(plan, bars, index, fees, tick, staged, *, owner):
    if owner != "system" or not positive(tick):
        raise ValueError("requires system ownership and verified tick")
    p = plan
    d = p.side
    first = bars[index]
    if first.end != p.expiry or (
        first.high < p.entry if d == 1 else first.low > p.entry
    ):
        return None
    entry = max(p.entry, first.open) if d == 1 else min(p.entry, first.open)
    unit = d * (entry - p.stop)
    target = p.target
    partial = grid((entry + target) / 2, tick, d)
    enabled = (
        staged
        and d * (target - partial) > 0
        and d * (partial - entry) > FEE * (entry + partial)
    )
    stop = p.stop
    remaining = 1.0
    gross = carry = peak = 0.0
    costs = FEE * entry
    first_end = None
    ambiguous = False
    ladder = []
    last = min(index + 96, len(bars))
    if p.exit_by is not None:
        last = min(last, index + (p.exit_by - p.end) // STEP)
    if last <= index or unit <= 0:
        raise ValueError("bad horizon")

    def close(size, price):
        nonlocal gross, remaining, costs
        if not 0 < size <= remaining:
            raise ValueError("overclose")
        gross += size * d * (price - entry)
        costs += size * price * FEE
        remaining -= size

    for j in range(index, last):
        b = bars[j]
        if j > index:
            carry += fees.get(b.end - STEP, 0.0) * b.open * d * remaining
        if d * (b.open - target) >= 0:
            close(remaining, b.open)
            reason = "gap_target"
            break
        if j > index and d * (b.open - stop) <= 0:
            close(remaining, b.open)
            reason = "stop"
            break
        # Known opening print precedes the unknown intrabar path.
        if enabled and first_end is None and d * (b.open - partial) >= 0:
            close(0.5, b.open)
            first_end = b.end
        if b.low <= stop if d == 1 else b.high >= stop:
            level = partial if enabled and first_end is None else target
            ambiguous = (j == index and d * (first.open - p.entry) < 0) or (
                b.high >= level if d == 1 else b.low <= level
            )
            close(remaining, stop)
            reason = "stop"
            break
        favorable = b.high if d == 1 else b.low
        if enabled and first_end is None and d * (favorable - partial) >= 0:
            close(0.5, partial)
            first_end = b.end
        if d * (favorable - target) >= 0:
            close(remaining, target)
            reason = "target"
            break
        if j == last - 1:
            close(remaining, b.close)
            reason = "time"
            break
        mark = (
            gross
            + remaining * d * (b.close - entry)
            - costs
            - remaining * b.close * FEE
            - carry
        ) / unit
        peak = max(peak, mark)
        if first_end is not None:
            # Assume the remaining half bears its own share of entry and funding.
            # Updated protective levels apply from the NEXT open, never retroactively.
            basis = (entry * (1 + d * FEE) + d * max(0.0, carry / remaining)) / (
                1 - d * FEE
            )
            proposal = basis
            if d * (b.close - entry) >= 0.75 * d * (target - entry):
                proposal = ratchet(d, basis, (basis + b.close) / 2)
            candidate = ratchet(d, stop, grid(proposal, tick, d))
            if candidate != stop:
                ladder.append((b.end, candidate))
                stop = candidate
    assert remaining == 0 and d * (stop - p.stop) >= 0
    net = (gross - costs - carry) / unit
    return {
        "market": p.market,
        "symbol": p.symbol,
        "setup": p.setup,
        "signal": p.end,
        "side": d,
        "entry": entry,
        "stop": p.stop,
        "target": p.target,
        "first_target": partial if enabled else None,
        "first_end": first_end,
        "last_stop": stop,
        "updates": len(ladder),
        "exit_end": b.end,
        "reason": reason,
        "ambiguous": int(ambiguous),
        "gross_r": gross / unit,
        "fee_r": costs / unit,
        "funding_r": carry / unit,
        "net_r": net,
        "stress_r": net - costs / unit,
        "peak_close_r": peak,
        "giveback_r": max(0.0, peak - net) if peak > 0 else 0.0,
        "positive_to_loss": int(peak > 0 and net <= 0),
        "before_first": int(first_end is None),
    }


def metrics(label, period, rows):
    n = len(rows)
    if not n:
        return {"policy": label, "period": period, "n": 0}
    increments = defaultdict(float)
    for r in rows:
        increments[r["exit_end"]] += r["net_r"]
    total = high = drawdown = 0.0
    for _, gain in sorted(increments.items()):
        total += gain
        high = max(total, high)
        drawdown = max(drawdown, high - total)
    return {
        "policy": label,
        "period": period,
        "n": n,
        "first": sum(r["first_end"] is not None for r in rows),
        "net_r": fmean(r["net_r"] for r in rows),
        "stress_r": fmean(r["stress_r"] for r in rows),
        "wins": sum(r["net_r"] > 0 for r in rows),
        "worst_r": min(r["net_r"] for r in rows),
        "closed_drawdown_r": drawdown,
        "peak_n": sum(r["peak_close_r"] > 0 for r in rows),
        "turned_loss": sum(r["positive_to_loss"] for r in rows),
        "avg_giveback_r": fmean(r["giveback_r"] for r in rows),
        "partial_then_loss": sum(
            r["first_end"] is not None and r["net_r"] <= 0 for r in rows
        ),
    }


def run(cache, folder, config, destination):
    import numpy as np

    plans = [
        Plan(**v)
        for v in json.loads((folder / "plans.json").read_text(encoding="utf8"))
    ]
    destination.mkdir(parents=True, exist_ok=False)
    results = [{}, {}]
    for market, file in (("stock", "stock_specs.json"), ("crypto", "specs.json")):
        specs = json.loads((cache / file).read_text(encoding="utf8"))
        for symbol in config[market]:
            tick = float(specs[symbol]["tickSz"])
            with np.load(cache / (symbol + ".npz"), allow_pickle=False) as data:
                bars = [
                    Bar(
                        int(t / 1000) + STEP,
                        float(o),
                        float(h),
                        float(l),
                        float(c),
                        True,
                    )
                    for t, o, h, l, c in data["bars"][:, :5]
                    if t < config["end"] * 1000
                ]
                fees = {int(t / 1000): float(v) for t, v in data["funding"]}
            offsets = {b.end: i for i, b in enumerate(bars)}
            for p in (x for x in plans if x.symbol == symbol):
                i = offsets[p.expiry]
                ref = simulate(p, bars, i, fees)
                for staged in (False, True):
                    e = path(p, bars, i, fees, tick, staged, owner="system")
                    if not staged:
                        assert bool(e) == bool(ref)
                        if e:
                            assert (
                                e["exit_end"] == ref["exit_end"]
                                and abs(e["net_r"] - ref["net_r"]) < 1e-9
                            )
                    if e:
                        results[int(staged)][p.end, p.symbol] = e
    split = (config["begin"] + config["end"]) // 2
    summary = []

    def record(label, rows):
        for period, sample in (
            ("all", rows),
            ("early", [r for r in rows if r["signal"] < split]),
            ("later", [r for r in rows if r["signal"] >= split]),
            ("crypto", [r for r in rows if r["market"] == "crypto"]),
            ("stock", [r for r in rows if r["market"] == "stock"]),
        ):
            summary.append(metrics(label, period, sample))

    for name, events in zip(("original", "staged"), results, strict=True):
        _, selected, _ = trial(plans, events, 5, "batch", lambda p: True)
        subset = [(r["signal"], r["symbol"]) for r in selected if r["filled"]]
        rows = [events[k] for k in subset]
        export(destination / (name + ".csv"), rows)
        record(name, rows)
        if name == "original":
            paired = [results[1][k] for k in subset]
            record("same_entries_staged", paired)
            export(destination / "paired.csv", paired)
        screen, _ = screening(list(events.values()), split)
        export(destination / (name + "_screen.csv"), screen)
        eligible = {(r["market"], r["setup"]) for r in screen if r["pass_research"]}
        _, filtered, _ = trial(
            [p for p in plans if p.end >= split],
            events,
            5,
            "batch",
            lambda p, passed=eligible: (p.market, p.setup) in passed,
        )
        evaluated = [events[r["signal"], r["symbol"]] for r in filtered if r["filled"]]
        export(destination / (name + "_screened_later.csv"), evaluated)
        summary.append(metrics(name, "screened_later", evaluated))
    export(destination / "summary.csv", summary)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for arg in ("cache", "results", "study", "output"):
        a.add_argument(arg, type=Path)
    args = a.parse_args()
    run(
        args.cache,
        args.results,
        json.loads(args.study.read_text(encoding="utf8")),
        args.output,
    )
