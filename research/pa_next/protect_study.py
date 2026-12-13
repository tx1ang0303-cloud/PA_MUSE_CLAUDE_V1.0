"""Frozen PA41/42 paper accounts with matched and reallocated protection tests."""

import hashlib
import sys
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import lru_cache
from math import fsum, inf, isfinite, nextafter
from pathlib import Path
from types import SimpleNamespace

from analog_study import account
from attempt_pool import SPAN, Union, join
from attempt_run import inventory
from balance_study import StudyTape
from bar_protection import TRIALS as EXIT_TRIALS
from chain_check import verify_positions
from chain_study import cost, iso
from compare import export, loadcsv
from entry_study import FEES, FIELDS, weekly
from entry_verify import loss_groups
from legs_inputs import rates
from level_study import create, select
from recent_inputs import END, LEFT, rd
from recent_replay import PERIODS, interval, pick
from regime_study import replay
from session_setup import WINDOWS
from verify_minute import require, same
from wave_pool import calendar
from window_costs import concentration

FAMILIES = ("bounce", "pullback", "touch", "retest")
TRIALS = (*EXIT_TRIALS, "runner_cap")
SAMPLES = ("all", "reserve", "rolling")
TRACES = ["bar_at", "soft_at", "flat_at", "runner_at", "changed", "runner_high"]


@contextmanager
def source(folder, sample):
    def cached(path):
        tape = stack.enter_context(StudyTape(path))
        tape.prices = lru_cache(None)(tape._fetch)
        return tape, create(tape, path)

    old = WINDOWS["late"]
    try:
        with ExitStack() as stack:
            if sample == "rolling":
                WINDOWS["late"] = (LEFT - 7200, END)
                tape, db = cached(folder / "input")
                db.source = rd(folder / "input/origins.json")
                bounds = PERIODS[sample]
                starts = [bounds[0]]
            elif sample == "reserve":
                tape, db = cached(folder / "data/reserve")
                bounds = db.bounds["late"]
                starts = db.starts("late")
            elif sample == "all":
                tape, db = cached(folder / "data/inputs")
                for part in ("extra", "broad"):
                    t, x = cached(folder / "data" / part)
                    tape, db = Union(tape, t), join(db, x)
                bounds = SPAN
                starts = calendar("all")
            else:
                raise ValueError("unknown window")
            require(starts[0] == bounds[0])
            yield tape, db, bounds, starts
    finally:
        WINDOWS["late"] = old


def original(db, sample, family):
    if sample == "rolling":
        return pick(db, sample, family)
    return select(db, "all" if sample == "all" else "late", family)


def one(tape, db, key, trial):
    p = db.plans[key]
    prices, funding = tape.prices(db.series[key], p.symbol)
    event = replay(
        p,
        db.table[key],
        tape.meta,
        set(),
        prices,
        rates(funding, p.end),
        rule="reserve",
        overlay="staged",
        not_before=p.end,
        wait_minutes=15,
        take_bounce=True,
        trial=trial,
    )
    b = db.events["bounce"][key]
    require(event and not event["missing"] and event["exit_end"] <= b["exit_end"])
    for tag in ("entry", "entry_time", "initial_stop", "unit", "target", "half"):
        same(event[tag], b[tag])
    require(p.side * (event["stop"] - p.stop) >= 0)
    if event["runner_at"]:
        require(event["first"] > 0 and not event["trim"])
    return event


def slip(e, qty):
    if e["reason"] not in ("gap_stop", "stop", "crossed_guard"):
        return 0.0
    remaining = 0.5 if e["first"] or e["trim"] else 1.0
    return qty * remaining * e["final_px"] * 0.0005


def cap_request(plan, limit, request):
    if request is None:
        return 0.0
    stamp, amount, qty = request
    if stamp != plan.end or not all(
        isfinite(x) and x > 0 for x in (limit, amount, qty)
    ):
        raise ValueError("mismatched reference reservation")
    # One ULP prevents truncation of an exactly fitting lot when decoding
    # the baseline Decimal amount stored as float. Recheck actual quantities.
    return min(limit, nextafter(amount, inf))


def group(tape, db, v, fee, bounds, starts, trial, reference, *, run_account=account):
    base = None
    restarts = []
    for i, start in enumerate(starts):
        current = db
        if trial == "runner_cap":
            current = copy(db)
            reserve = reference[fee, start][0]
            current.caps = {
                p.key: cap_request(p, db.caps[p.key], reserve.get(p.key))
                for p in v.seq
                if p.end >= start
            }
        fills, orders, _, counts, money, cash = run_account(current, tape, v, fee, start)
        if trial == "base":
            requests = {r["key"]: (r["signal"], r["margin"], r["qty"]) for r in orders}
            require(len(requests) == len(orders))
            reference[fee, start] = (requests, {x["key"]: x["net"] for x in fills})
        if trial == "runner_cap":
            for row in orders:
                stamp, amount, qty = reserve[row["key"]]
                require(
                    row["signal"] == stamp
                    and row["margin"] <= amount
                    and row["qty"] <= qty
                )
        old = reference[fee, start][1]
        expanded = sum(
            x["net"] < min(0.0, old.get(x["key"], 0.0)) - 1e-8 for x in fills
        )
        z = concentration(fills)
        restarts.append(
            dict(
                start=iso(start),
                slots=counts["peak_slots"],
                expanded=expanded,
                **z,
                **money,
            )
        )
        if i:
            continue
        clock, nav, peaks, risk = verify_positions(
            fills, v.entries, tape, db.series, fee, cash, bounds=bounds
        )
        weeks = weekly(cash, bounds)
        same(weeks.sum(), z["net"])
        markets = {
            m: concentration([x for x in fills if x["market"] == m])
            for m in ("stock", "crypto")
        }
        detail = []
        for x, y in zip(fills, peaks, strict=True):
            key = x["key"]
            require(key == y["key"])
            q = x["qty"] * float(tape.meta[x["symbol"]]["ctVal"])
            r = {k: x[k] for k in FIELDS}
            detail.append(
                dict(
                    **r,
                    **{k: x.get(k, 0) for k in TRACES},
                    peak=y["peak"],
                    slip=slip(x, q),
                    units=q,
                    ambiguous=x["ambiguous"],
                    zero=x["zero"],
                )
            )
        row = dict(
            **z,
            **money,
            **risk,
            orders=len(orders),
            slots=counts["peak_slots"],
            stock=markets["stock"]["n"],
            stock_net=markets["stock"]["net"],
            stock_less_best=markets["stock"]["excluding_best"],
            crypto_less_best=markets["crypto"]["excluding_best"],
            worst=min([x["net"] for x in fills] + [0.0]),
            streak=max([x["streak"] for x in loss_groups(fills)] + [0]),
            extra_stop=z["net"] - fsum(x["slip"] for x in detail),
            second=sum(x["reason"] in ("target", "gap_target") for x in fills),
            trimmed=sum(bool(x["trim"]) for x in fills),
            giveback=fsum(max(0, x["peak"] - max(0, x["net"])) for x in detail),
            ending_nav=float(nav[-1]),
            nav_back=float(max(nav) - nav[-1]),
            **interval(weeks),
        )
        base = row, weeks, detail, clock, nav
    row, weeks, detail, clock, nav = base
    row.update(
        starts=len(starts),
        positive_starts=sum(z["net"] > 0 for z in restarts),
        floor_breaks=sum(z["breaches"] for z in restarts),
    )
    return row, weeks, detail, restarts, clock, nav


def matched(tape, db, v, before, bp, bounds):
    alt = cost(v.entries, bp)
    fills = []
    for x in before:
        e = alt[x["key"]]
        fills.append(
            dict(**e, qty=x["qty"], risk=x["risk"], net=x["risk"] * e["net_r"])
        )
    _, _, marks, _ = verify_positions(
        fills, v.entries, tape, db.series, bp, [], bounds=bounds
    )
    result = []
    for x, e, m in zip(before, fills, marks, strict=True):
        require(x["key"] == e["key"] == m["key"])
        new = e["net"]
        was = x["net"]
        diff = new - was
        result.append(
            dict(
                key=x["key"],
                market=x["market"],
                entry_time=x["entry_time"],
                side=x["side"],
                units=x["units"],
                original=was,
                net=new,
                delta=diff,
                peak=m["peak"],
                prior_peak=x["peak"],
                lost_more=int(new < min(was, 0) - 1e-8),
                green_loss=int(m["peak"] > 1e-8 and new < 0),
                prior_green_loss=int(x["peak"] > 1e-8 and was < 0),
                old_end=x["exit_end"],
                new_end=e["exit_end"],
                old_second=int(x["reason"] in ("target", "gap_target")),
                new_second=int(e["reason"] in ("target", "gap_target")),
                old_first=int(bool(x["first"])),
                new_first=int(bool(e["first"])),
                net_slip=new - slip(e, x["units"]),
                **{k: e.get(k, 0) for k in TRACES},
            )
        )
    return result


def study(folder, out):
    protocol = Path(__file__).with_name("protect_protocol.json")
    require(
        hashlib.sha256(
            protocol.with_name("protect_cap.json").read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        == "f80fc458a390fea103a25d8fcafe1581c079355f1f1e4239e565f7dfa6704310"
    )
    require(
        hashlib.sha256(
            protocol.with_name("protect_addendum.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "841c8841b8dcfb3cecd247772d66b7b99da3a3aad7a84b94e2026b6032f72b3e"
    )
    require(
        hashlib.sha256(protocol.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == "b6e4e25015643e5b66a4f2f23c57796a8e37bade32beac4ebd83d9a0d3d25320"
    )
    out.mkdir()
    accounts, states, all_trades, pairs, weeks, paths = [], [], [], [], [], []
    for sample in SAMPLES:
        with source(folder, sample) as (tape, db, bounds, starts):
            control = folder / "controls" / sample
            gold = rd(control / "summary.json")
            rest = {
                (x["rule"], int(x["fee"]), x["start"]): x
                for x in loadcsv(control / "starts.csv")
            }
            trial_event = lru_cache(None)(lambda k, m: one(tape, db, k, m))
            for name in FAMILIES:
                base = original(db, sample, name)
                ref = {}
                reference = {}
                for trial in ("base", *TRIALS):
                    v = SimpleNamespace(**vars(base))
                    if trial != "base":
                        rule = "runner" if trial == "runner_cap" else trial
                        v.entries = {k: trial_event(k, rule) for k in base.entries}
                    for fee in FEES:
                        idx = {
                            "sample": sample,
                            "family": name,
                            "trial": trial,
                            "fee": fee,
                        }
                        row, w, detail, roll, clock, nav = group(
                            tape, db, v, fee, bounds, starts, trial, reference
                        )
                        if trial == "base":
                            ref[fee] = (w, detail)
                            prev = gold[name + "_" + str(fee)]
                            for f in (
                                "n",
                                "net",
                                "wins",
                                "positive_to_loss",
                                "dd",
                                "debit",
                                "worst",
                                "back",
                                "first",
                                "trim",
                            ):
                                same(prev[f], row[f if f != "trim" else "trimmed"])
                            for x in roll:
                                for k in (
                                    "n",
                                    "net",
                                    "wins",
                                    "slots",
                                    "max_single",
                                    "max_total",
                                    "back",
                                ):
                                    same(x[k], rest[name, fee, x["start"]][k])
                        row.update(paired_lower=interval(w - ref[fee][0])["lower"])
                        accounts.append(dict(**idx, **row))
                        states.extend(dict(**idx, **x) for x in roll)
                        all_trades.extend(dict(**idx, **x) for x in detail)
                        if fee == 14:
                            weeks.extend(
                                dict(**idx, i=i, net=n) for i, n in enumerate(w)
                            )
                            for point, value in zip(clock, nav, strict=True):
                                paths.append(dict(**idx, time=int(point), nav=value))
                            if trial != "base":
                                pairs.extend(
                                    dict(**idx, **r)
                                    for r in matched(
                                        tape, db, v, ref[fee][1], fee, bounds
                                    )
                                )
                print(sample, name, "ok", flush=True)
            trial_event.cache_clear()
    for fn, rows in (
        ("accounts", accounts),
        ("starts", states),
        ("trades", all_trades),
        ("matched", pairs),
        ("weeks", weeks),
        ("paths", paths),
    ):
        export(out / (fn + ".csv"), rows)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("protect_study.py SOURCE NEW_OUTPUT [REFERENCE]")
    src, dest = map(Path, sys.argv[1:3])
    study(src, dest)
    if len(sys.argv) == 4:
        require(inventory(dest) == inventory(Path(sys.argv[3])))
        print("Reproduction matched")
