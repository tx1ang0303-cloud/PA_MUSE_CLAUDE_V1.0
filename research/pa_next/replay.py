"""Deterministic bar replay and diagnostic event study. Requires numpy and external data."""

import argparse
import csv
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from structure import STEP, WINDOW, Bar, evaluate, opportunity


def hourly_bars(bars, sessions=None):
    """Nonoverlapping complete hours. Exclude the partial hour at a session close."""
    anchors = None
    if sessions is not None:
        anchors = set()
        for start, end in sessions:
            if end - start not in (12600, 23400) or start % STEP:
                raise ValueError("bad session")
            anchors.update(range(start + 3600, end + 1, 3600))
    out = []
    for i in range(3, len(bars)):
        end = bars[i].end
        if end % 3600 if anchors is None else end not in anchors:
            continue
        block = bars[i - 3 : i + 1]
        if any(
            not b.valid() or b.end != end - (3 - j) * STEP for j, b in enumerate(block)
        ):
            raise ValueError("bad aggregation")
        out.append(
            Bar(
                end,
                block[0].open,
                max(b.high for b in block),
                min(b.low for b in block),
                block[-1].close,
                True,
            )
        )
    return out


def simulate(plan, bars, index, fees):
    bar = bars[index]
    side = plan.side
    if bar.end != plan.expiry or (
        bar.high < plan.entry if side == 1 else bar.low > plan.entry
    ):
        return None
    price = max(plan.entry, bar.open) if side == 1 else min(plan.entry, bar.open)
    risk = abs(price - plan.stop)
    last = min(index + 96, len(bars))
    if plan.exit_by is not None:
        last = min(last, index + (plan.exit_by - plan.end) // STEP)
    carry = 0.0
    ambiguous = False
    for number in range(index, last):
        current = bars[number]
        if number > index:
            carry += fees.get(current.end - STEP, 0.0) * current.open * side
        if side * (current.open - plan.target) >= 0:
            fill = current.open
            reason = "gap_target"
            break
        stopped = current.low <= plan.stop if side == 1 else current.high >= plan.stop
        reached = (
            current.high >= plan.target if side == 1 else current.low <= plan.target
        )
        if stopped:
            fill = (
                min(plan.stop, current.open)
                if side == 1
                else max(plan.stop, current.open)
            )
            if number == index:
                fill = plan.stop
            ambiguous = reached or (
                number == index and side * (current.open - plan.entry) < 0
            )
            reason = "stop"
            break
        if reached:
            fill = plan.target
            reason = "target"
            break
    else:
        number = last - 1
        fill = bars[number].close
        reason = "sample_end" if number == len(bars) - 1 else "time"
    gross = side * (fill - price)
    cost = (price + fill) * 0.0007
    return {
        "symbol": plan.symbol,
        "market": plan.market,
        "setup": plan.setup,
        "side": side,
        "wave_start": plan.wave_start,
        "extreme_end": plan.extreme_end,
        "known_at": plan.known_at,
        "signal": plan.end,
        "local": datetime.fromtimestamp(
            plan.end, timezone(timedelta(hours=8))
        ).isoformat(),
        "trigger": plan.entry,
        "entry": price,
        "stop": plan.stop,
        "target": plan.target,
        "exit": fill,
        "exit_end": bars[number].end,
        "reason": reason,
        "ambiguous": int(ambiguous),
        "risk": risk,
        "gross_r": gross / risk,
        "fee_r": cost / risk,
        "funding_r": carry / risk,
        "net_r": (gross - cost - carry) / risk,
        "stress_r": (gross - 2 * cost - carry) / risk,
    }


def symbol_test(job):
    import numpy as np

    cache, study, market, symbol, spec = job
    if not symbol.isascii() or not symbol.isalnum() or symbol != symbol.upper():
        raise ValueError("invalid symbol")
    with np.load(cache / (symbol + ".npz"), allow_pickle=False) as archive:
        raw, rates = archive["bars"], archive["funding"]
    if (
        not np.isfinite(raw).all()
        or not np.all(np.diff(raw[:, 0]) == 900000)
        or not np.all(raw[:, 0] % 900000 == 0)
        or not np.isfinite(rates).all()
        or not len(rates)
        or rates[0, 0] > study["begin"] * 1000
        or rates[-1, 0] < (study["end"] - 28800) * 1000
        or not np.all(rates[:, 0] % 900000 == 0)
        or not np.all((np.diff(rates[:, 0]) > 0) & (np.diff(rates[:, 0]) <= 28800000))
    ):
        raise ValueError("invalid market data")
    if (
        raw[0, 0] > 1000 * (study["begin"] - WINDOW * STEP)
        or raw[-1, 0] + 900000 < study["end"] * 1000
    ):
        raise ValueError("incomplete coverage")
    bars = [
        Bar(
            int(stamp / 1000) + STEP,
            float(opening),
            float(high),
            float(low),
            float(close),
            True,
        )
        for stamp, opening, high, low, close in raw[:, :5]
        if stamp < study["end"] * 1000
    ]
    if not all(bar.valid() for bar in bars):
        raise ValueError("bad OHLC")
    fees = {int(stamp / 1000): float(rate) for stamp, rate in rates}
    cash = market == "stock"
    previous = {}
    if cash:
        previous = {
            a: study["sessions"][max(0, i - 4) : i]
            for i, (a, b) in enumerate(study["sessions"])
        }
        schedule = {
            stamp: (opening, close)
            for opening, close in study["sessions"]
            for stamp in range(opening + STEP, close + 1, STEP)
        }
        eligible = [bar for bar in bars if bar.end in schedule]
        offsets = {bar.end: index + 1 for index, bar in enumerate(eligible)}
    tick = float(spec["tickSz"])
    minutes = study.get("signal_minutes", 15)
    if minutes not in (15, 60):
        raise ValueError("unsupported bar interval")
    if minutes == 60:
        hours = hourly_bars(bars, study["sessions"] if cash else None)
        seen = {b.end: i + 1 for i, b in enumerate(hours)}
    records, counts, orders = [], Counter(), []
    for index in range(WINDOW, len(bars)):
        end = bars[index - 1].end
        if end < study["begin"]:
            continue
        session = None
        history = bars[index - WINDOW : index]
        if cash:
            if end not in offsets:
                continue
            offset = offsets[end]
            session = schedule[end]
            history = eligible[offset - WINDOW : offset]
        if minutes == 60:
            if end not in seen or cash and end >= session[1] - 2 * STEP:
                continue
            i = seen[end]
            if i < WINDOW:
                raise ValueError("missing warmup")
            plan, reason = opportunity(
                symbol,
                market,
                hours[i - WINDOW : i],
                tick,
                session[1] - STEP if cash else None,
                0.0007,
                cadence=3600,
            )
        else:
            plan, reason = evaluate(
                symbol,
                market,
                history,
                tick,
                end,
                session=session,
                history=previous.get(session[0]) if cash else None,
            )
        if reason in {
            "invalid_history",
            "invalid_input",
            "incomplete_session",
            "discontinuous",
        }:
            raise ValueError(reason)
        counts[reason] += 1
        if plan is None:
            continue
        orders.append(asdict(plan))
        event = simulate(plan, bars, index, fees)
        if event is None:
            counts["expired"] += 1
        else:
            counts["triggered"] += 1
            records.append(event)
    return records, dict(counts), orders


def summaries(events, begin, end):
    result = []
    for market in ("crypto", "stock"):
        for label in ("all", "H1", "H2", "L1", "L2", "range_failure"):
            for period in ("all", "first", "second"):
                sample = [
                    row
                    for row in events
                    if row["market"] == market
                    and (label == "all" or row["setup"] == label)
                    and (
                        period == "all"
                        or (row["signal"] < (begin + end) // 2) == (period == "first")
                    )
                ]
                size = len(sample)
                if not size:
                    continue
                result.append(
                    {
                        "market": market,
                        "label": label,
                        "period": period,
                        "events": size,
                        "days": len({row["local"][:10] for row in sample}),
                        "wins": sum(row["net_r"] > 0 for row in sample),
                        "net_r": sum(row["net_r"] for row in sample) / size,
                        "stress_r": sum(row["stress_r"] for row in sample) / size,
                        "ambiguous": sum(row["ambiguous"] for row in sample),
                    }
                )
    return result


def run(cache, study, destination, jobs):
    tasks = []
    for market, filename in (("stock", "stock_specs.json"), ("crypto", "specs.json")):
        specs = json.loads((cache / filename).read_text(encoding="utf8"))
        tasks.extend(
            (cache, study, market, symbol, specs[symbol]) for symbol in study[market]
        )
    if len({task[3] for task in tasks}) != len(tasks):
        raise ValueError("duplicate symbol")
    destination.mkdir(parents=True, exist_ok=False)
    events, counts, plans = [], {}, []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task, (records, reasons, orders) in zip(
            tasks, pool.map(symbol_test, tasks)
        ):
            events.extend(records)
            plans.extend(orders)
            counts[task[3]] = reasons
    plans.sort(key=lambda row: (row["end"], row["symbol"]))
    (destination / "plans.json").write_text(
        json.dumps(plans, allow_nan=False), encoding="utf8"
    )
    events.sort(key=lambda row: (row["signal"], row["symbol"]))
    (destination / "counts.json").write_text(
        json.dumps(counts, indent=2), encoding="utf8"
    )
    for name, rows in (
        ("events", events),
        ("summary", summaries(events, study["begin"], study["end"])),
    ):
        with (destination / (name + ".csv")).open(
            "x", encoding="utf-8-sig", newline=""
        ) as stream:
            if rows:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    print(len(events), "simulated events")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=3)
    params = parser.parse_args()
    run(
        params.cache,
        json.loads(params.config.read_text(encoding="utf8")),
        params.output,
        params.jobs,
    )
