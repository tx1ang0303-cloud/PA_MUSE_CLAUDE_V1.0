"""Independent cash, price, grid, timing and fixed-quantity checks for PA49."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from decimal import ROUND_CEILING
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from opening_paths import read
from opening_review import independent_cost, review
from opening_study import POOLS
from protect_review import select
from protect_study import FEES, matched
from recent_inputs import END, SHIFT
from slice_guard import SYNC
from slice_study import FILTERS, LABELS, check_protocol, inputs
from verify_minute import require, same


def check_path(e, ref, p, tape, label):
    d, entry, unit = p.side, e["entry"], e["unit"]
    start, end = e["entry_time"], e["exit_end"]
    sale = e["trim"] or e["first"]
    a, f = tape.prices("range", p.symbol)
    i, j = a[:, 0].searchsorted([start, end])
    bars = a[i:j]
    require(bars[0, 0] == start and len(bars) * 60 == end - start)
    if label in SYNC:
        require(end <= ref["exit_end"])
    if label == "union":
        require(e == ref)
    same(ref["entry"], entry)
    require(start == ref["entry_time"] and not (e["trim"] and e["first"]))
    require(not sale or start <= sale < end)
    gross, fee = independent_cost(dict(e, units=1), 7)
    left, right = f[:, 0].searchsorted([start + 1, end])
    rates = {int(t): v for t, v in f[left:right]}
    payments = {t: float(d * r * bars[(t - start) // 60, 1]) for t, r in rates.items()}
    carry = fsum(v * (0.5 if sale and t > sale else 1) for t, v in payments.items())
    for value, key in (
        (gross, "gross_r"),
        (fee, "cost_r"),
        (carry, "carry_r"),
        (gross - fee - carry, "net_r"),
    ):
        same(value / unit, e[key])
    when = e.get("slice_time", 0)
    if not label.startswith("slice_") or label == "slice_trail":
        require(not when and not e.get("slice_arm"))
        return
    buffered = label.endswith("_buffer")
    cost = D(".0019" if buffered else ".0014")
    slip = D(str(p.entry)) * (D(".0005") if buffered else 0)
    tick = D(str(tape.meta[p.symbol]["tickSz"]))
    booked, barrier = 0.0, None
    available = f[f[:, 0].searchsorted(start - 28800) : right]
    updates = []
    for time, op, hi, lo, close, volume in bars:
        t = int(time)
        booked += payments.get(t, 0.0)
        if volume == 0:
            continue
        adverse = lo if d == 1 else hi
        if when == t:
            require(sale == t and e["trim"] == t and barrier is not None)
            require(d * (adverse - float(barrier)) <= 0)
            price = d * min(d * op, d * float(barrier))
            same(price / float(tick), e["trim_px"] / float(tick))
            same(price, e["slice_px"])
        if t == sale or t + 60 == end:
            break
        if barrier is not None:
            require(d * (adverse - float(barrier)) > 0)
        ready = t + 60
        boundary = ready // 3600 * 3600
        reserve = 0.0
        if ready - boundary >= 2700:
            reserve = p.entry * max(
                [0.0]
                + [
                    float(d * r)
                    for ts, r in available
                    if boundary - 25200 <= ts <= boundary
                ]
            )
        # Signed-axis cost solution independent of the strategy's grid function.
        needed = (
            (d + cost) * D(str(entry))
            + slip
            + max(D(0), D(str(booked)))
            + D(str(reserve))
        ) / (1 - d * cost)
        candidate = (needed / tick).to_integral_value(rounding=ROUND_CEILING) * tick
        diff = d * D(str(close)) - candidate
        if (
            barrier is None
            and diff >= tick
            or (barrier is not None and candidate > d * barrier and diff > 0)
        ):
            barrier = d * candidate
            updates.append((ready, float(barrier), close, booked, reserve))
    require(not when or when == sale == e["trim"])
    require(len(updates) == len(e["slice_log"]))
    require(e["slice_arm"] == (updates[0][0] if updates else 0))
    for actual, expected in zip(e["slice_log"], updates, strict=True):
        for u, v in zip(actual, expected, strict=True):
            same(u / float(tick), v / float(tick))
    same(float(barrier or 0) / float(tick), e["slice_stop"] / float(tick))


def check_root(prior, out, book, tape):
    db = read(prior)
    require(set(book) == set(LABELS))
    totals = []
    for rule in LABELS:
        events = book[rule]
        require(events.keys() == db.events["runner"].keys())
        for k, e in events.items():
            require(k == e["key"])
            check_path(e, db.events["runner"][k], db.plans[k], tape, rule)
        for fee in FEES:

            def net(x, fee=fee):
                return x["net_r"] - x["cost_r"] * (fee - 7) / 7

            totals.append(
                {
                    "variant": rule,
                    "fee": fee,
                    "paths": len(events),
                    "armed": sum(bool(e.get("slice_arm")) for e in events.values()),
                    "sold": sum(bool(e.get("slice_time")) for e in events.values()),
                    "longer": sum(
                        e["exit_end"] > book["union"][k]["exit_end"]
                        for k, e in events.items()
                    ),
                    "worse": sum(
                        net(e) < min(0, net(book["union"][k])) - 1e-8
                        for k, e in events.items()
                    ),
                }
            )
    export(out / "coverage.csv", totals)


def equal_control(prior, actual, rule):
    for name in ("accounts", "trades", "orders", "starts", "weeks", "plans", "periods"):
        p = prior / (name + ".csv")
        if not p.exists():
            require(not (actual / p.name).exists())
            continue
        old = select(loadcsv(p), variant=rule)
        new = select(loadcsv(actual / p.name), variant="union")
        ignore = {
            "variant",
            "retained",
            "new",
            "worse",
            "fixed",
            "delta",
            "paired_lower",
            "paired_upper",
        }
        for a, b in zip(old, new, strict=True):
            require(a.keys() == b.keys())
            for k in a.keys() - ignore:
                if a[k] != b[k]:
                    same(a[k], b[k])


def attribution(before, after, tape, book, origins, rule, audit):
    db = read(before)
    summary, detail = [], []
    for pool in POOLS:
        for fee in FEES:
            folder = f"{pool}_{fee}"
            equal_control(before / folder, after / folder, rule)
            trades = loadcsv(after / folder / "trades.csv")
            reference = [
                {
                    **x,
                    **{k: float(x[k]) for k in ("net", "risk", "qty", "units", "peak")},
                    **{
                        k: int(x[k])
                        for k in ("first", "exit_end", "entry_time", "side")
                    },
                }
                for x in select(trades, variant="union")
            ]
            bounds = (SHIFT if pool == "recent" else origins[0], END)
            for label in LABELS:
                tag = {"sample": pool, "fee": fee, "variant": label}
                actual = {x["key"]: x for x in select(trades, variant=label)}
                series = matched(
                    tape,
                    db,
                    SimpleNamespace(entries=book[label]),
                    reference,
                    fee,
                    bounds,
                )
                changes = []
                half_slip = 0.0
                for base, x in zip(reference, series, strict=True):
                    k = x["key"]
                    e = book[label][k]
                    trade = actual.get(k)
                    cut = e.get("slice_time", 0)
                    if trade:
                        same(
                            float(trade["net"]),
                            x["net"] * float(trade["qty"]) / base["qty"],
                        )
                        if cut:
                            half_slip += e["slice_px"] * float(trade["units"]) * 0.00025
                    group = (
                        "winner"
                        if x["original"] > 0
                        else "green"
                        if x["prior_green_loss"]
                        else "other"
                    )
                    row = dict(
                        **tag,
                        **x,
                        group=group,
                        symbol=e["symbol"],
                        entry=e["entry"],
                        arm=e.get("slice_arm", 0),
                        cut=cut,
                        cut_price=e.get("slice_px", 0),
                        cut_stop=e.get("slice_stop", 0),
                        end_price=e["final_px"],
                        end_reason=e["reason"],
                        actual=float(trade["net"]) if trade else "",
                        actual_units=float(trade["units"]) if trade else "",
                    )
                    changes.append(row)
                    detail.append(row)

                def amount(field, group=None, changes=changes):
                    return fsum(
                        x[field]
                        for x in changes
                        if group is None or x["group"] == group
                    )

                net = fsum(float(x["net"]) for x in actual.values())
                summary.append(
                    dict(
                        **tag,
                        original=amount("original"),
                        fixed=amount("net"),
                        allocated=net,
                        allocation=net - amount("net"),
                        delta=amount("delta"),
                        green=amount("delta", "green"),
                        winners=amount("delta", "winner"),
                        other=amount("delta", "other"),
                        green_recovered=sum(
                            x["group"] == "green" and x["net"] >= 0 for x in changes
                        ),
                        cuts=sum(
                            bool(book[label][k].get("slice_time")) for k in actual
                        ),
                        fixed_worse=sum(x["lost_more"] for x in changes),
                        longer=sum(x["new_end"] > x["old_end"] for x in changes),
                        missing=len(reference) - len(actual),
                        half_slip=half_slip,
                        after_slip=net
                        - half_slip
                        - fsum(float(x["slip"]) for x in actual.values()),
                    )
                )
    export(audit / "attribution.csv", summary)
    export(audit / "paired.csv", detail)


def panel_check(panel, src, before, root, origins, destination):
    destination.mkdir()
    book = json.loads((root / "exits.json").read_text())
    evidence = loadcsv(before / "evidence.csv")
    require(evidence == loadcsv(root / "evidence.csv"))
    accepted = {x["key"] for x in evidence if int(x["positive"])}
    with StudyTape(src) as tape:
        check_root(before, destination, book, tape)
        for rule in FILTERS:

            def admit(p, r, label, rule=rule):
                return p.end >= origins[0] and (rule == "union" or p.key in accepted)

            for name in ("rank.csv", "paths.json", "signals.csv"):
                require(
                    (root / rule / name).read_bytes() == (before / name).read_bytes()
                )
            review(
                src,
                root / rule,
                destination / rule,
                variants=LABELS,
                admit=admit,
                strict=True,
                origins=origins,
                exit_book=book,
            )
            attribution(
                before, root / rule, tape, book, origins, rule, destination / rule
            )
    print(panel, "audited", flush=True)


def audit(root, source, dest, expected=None):
    check_protocol()
    dest.mkdir()
    with (
        TemporaryDirectory(dir=dest) as temp,
        ProcessPoolExecutor(max_workers=3) as pool,
    ):
        jobs = [
            pool.submit(panel_check, *args, dest / args[0])
            for args in inputs(root, source, Path(temp))
        ]
        for job in jobs:
            job.result()
    if expected is not None:
        require(inventory(dest) == inventory(expected))
        print("Identical PA49 audit")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        raise SystemExit("slice_review.py PA48 STUDY NEW_DEST [EXPECTED]")
    audit(*map(Path, sys.argv[1:]))
