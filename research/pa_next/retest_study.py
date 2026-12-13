"""Portfolio replay for a new, closed-bar PA family. No order API."""

import json
from dataclasses import asdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive import TZ, utc
from balance_study import StudyTape
from chain_cash import Journal
from chain_check import resample, validate, verify_positions
from chain_study import FloorBudget, cost, iso
from compare import export, loadcsv
from entry_study import FIELDS, weekly
from entry_verify import loss_groups
from follow import decide
from legs_inputs import rates
from liquid_study import limit
from payoff_study import ranking
from regime_study import replay
from retest import signals
from retest_source import DATES
from safety import exposure
from verify_minute import require, same
from window_account import run
from window_costs import concentration
from window_order import Pending

# Filter, close confirmation, early net protection
ARMS = {
    "all": (None, False, False),
    "flag": ("flag", False, False),
    "lower": ("lower", False, False),
    "mixed": ("mixed", False, False),
    "allC": (None, True, False),
    "flagC": ("flag", True, False),
    "allT": (None, False, True),
    "flagT": ("flag", False, True),
    "select": (None, False, "other"),
}
FEES = (7, 14, 19)


def starts(n):
    a, b = DATES[n]
    first, last = [datetime.fromtimestamp(t, TZ) for t in (a, b)]
    return [a] + [
        utc(f"{y}-{m:02d}-01") // 1000
        for y in range(first.year, last.year + 1)
        for m in range(1, 13)
        if a < utc(f"{y}-{m:02d}-01") // 1000 < b
    ]


def reservation(p, w, confirm):
    z = decide(p, "confirm" if confirm else "focus", w, owner="system")
    hit = z.hit
    bar = w[15:]
    adverse = [
        int(t)
        for t, op, h, l, c, v in bar
        if v > 0
        and p.side * ((l if p.side == 1 else h) - p.stop) <= 0
        and (not hit or t <= hit)
    ]
    broken = adverse[0] if adverse else 0
    reason = z.reason
    if not confirm and broken and (not hit or broken < hit):
        hit = 0
        reason = "broken"
    # Reserve until expiry on failed triggers; no second admission in the same batch.
    return Pending(reason, hit + 60 if hit else p.expiry, z.cap, 0, hit, broken), z.arm


def build(tape, src, name, out):
    rows = signals(src, name)
    require(
        [{k: str(v) if v is not None else "" for k, v in r.items()} for r in rows]
        == [x for x in loadcsv(src / "signals.csv") if x["period"] == name]
    )
    choices = {}
    plans = {}
    caps = {}
    directions = {}
    events = {m: {} for m in ("normal", "confirmed", "protected")}
    states = {m: {} for m in (False, True)}
    clocks = []
    for r in rows:
        if not r["coverage"]:
            continue
        p = ranking(r, "floor")
        a, f = tape.prices(name, p.symbol)
        i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
        w = a[i:j]
        require(
            w.shape == (30, 6)
            and np.array_equal(w[:, 0], np.arange(p.end - 900, p.expiry, 60))
        )
        cap = r["cap"] = limit(w[:15], p.end)
        if cap < 90:
            continue
        k = p.key
        plans[k] = p
        choices[k] = r
        caps[k] = cap
        directions[(p.end, *exposure(p.market, p.symbol, p.side))] = 2
        for conf in (False, True):
            pending, arm = reservation(p, w, conf)
            states[conf][k] = pending
            for mode in ("confirmed",) if conf else ("normal", "protected"):
                event = None
                if pending.hit:
                    require(p.end <= arm <= pending.hit < p.expiry)
                    event = replay(
                        p,
                        r,
                        tape.meta,
                        set(),
                        a,
                        rates(f, p.end),
                        rule="reserve",
                        overlay="staged",
                        not_before=arm,
                        net_guard="trail" if mode == "protected" else None,
                    )
                if event:
                    require(
                        event["entry_time"] == pending.hit
                        and not event["missing"]
                        and p.side * (event["stop"] - p.stop) >= 0
                    )
                    events[mode][k] = event
                clocks.append(
                    dict(
                        key=k,
                        mode=mode,
                        arm=arm,
                        **asdict(pending),
                        executed=int(bool(event)),
                    )
                )
    export(out / "watch.csv", list(choices.values()))
    export(out / "clocks.csv", clocks)
    (out / "events.json").write_text(json.dumps(events, allow_nan=False))
    require(events["normal"].keys() == events["protected"].keys())
    return choices, plans, caps, directions, events, states


def policy(label, data):
    rows, plans, caps, guards, raw, states = data
    family, conf, guard = ARMS[label]
    seq = [p for k, p in plans.items() if family is None or rows[k]["family"] == family]
    events = {}
    for p in seq:
        mode = (
            "confirmed"
            if conf
            else "protected"
            if guard is True or guard == "other" and rows[p.key]["family"] != "flag"
            else "normal"
        )
        if p.key in raw[mode]:
            events[p.key] = raw[mode][p.key]
    return seq, events, states[conf]


def book(n, tape, data, seq, entries, pending, bp, arrival=None, execution=None):
    _, plans, caps, guards, _, _ = data
    periods = dict.fromkeys(plans, n)
    budget = FloorBudget()
    journal = Journal(tape, periods, bp)
    t, d, h, c = run(
        seq,
        tape.meta,
        caps,
        guards,
        pending,
        cost(entries, bp),
        shock=True,
        budget=budget,
        journal=journal,
        arrivals_test=arrival,
        execution=execution,
    )
    money = validate(t, d, h, budget, journal.entries, plans, tape.meta, "floor")
    require(
        c["peak_slots"] <= 5
        and money["max_single"] <= 0.002500001
        and money["max_total"] <= 0.012500001
    )
    return t, d, h, c, money, journal.entries


def complete(n, src, out):
    out.mkdir(parents=True)
    summary = {}
    rolls = []
    bounds = DATES[n]
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        data = build(tape, src, n, out)
        periods = dict.fromkeys(data[1], n)
        for bp in FEES:
            for label in ARMS:
                seq, entries, pending = policy(label, data)
                key = f"{label}_{bp}"
                for start in starts(n):
                    accepted = [p for p in seq if p.end >= start]
                    trades, orders, hist, c, money, records = book(
                        n, tape, data, accepted, entries, pending, bp
                    )
                    basic = concentration(trades)
                    rolls.append(
                        dict(
                            rule=label,
                            fee=bp,
                            start=iso(start),
                            **basic,
                            **money,
                            slots=c["peak_slots"],
                        )
                    )
                    if start != bounds[0]:
                        continue
                    _, _, peaks, exposure_stats = verify_positions(
                        trades, entries, tape, periods, bp, records, bounds=bounds
                    )
                    w = weekly(records, bounds)
                    same(sum(w), basic["net"])
                    if label == "all":
                        baseline = w
                    summary[key] = dict(
                        **basic,
                        **money,
                        **exposure_stats,
                        **resample(w),
                        signals=len(seq),
                        counts=c,
                        paired=resample(w - baseline),
                        worst=min([x["net"] for x in trades] + [0.0]),
                        streak=max([r["streak"] for r in loss_groups(trades)] + [0]),
                        trim=sum(int(bool(r["trim"])) for r in trades),
                        markets={
                            m: concentration([x for x in trades if x["market"] == m])
                            for m in ("crypto", "stock")
                        },
                    )
                    fields = FIELDS + ["family"]
                    for tag, rows in [
                        ("trades", [{k: t[k] for k in fields} for t in trades]),
                        ("cash", records),
                        ("orders", orders),
                        ("slots", hist),
                        ("peaks", peaks),
                        ("weeks", [dict(i=i, net=x) for i, x in enumerate(w)]),
                    ]:
                        export(out / (key + "_" + tag + ".csv"), rows)
                    if bp == 14:
                        print(
                            n,
                            label,
                            len(seq),
                            len(trades),
                            round(basic["net"], 4),
                            flush=True,
                        )
    export(out / "starts.csv", rolls)
    (out / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=1))


if __name__ == "__main__":
    import sys

    src, dst, *names = sys.argv[1:]
    for name in names or DATES:
        complete(name, Path(src), Path(dst) / name)
