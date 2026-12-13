"""Fixed B/24h entries. Recompute independent books, then hold original fills fixed."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export
from floor72_trade import EPS, POLICIES, Protected, Protection, check
from trend70_data import JOIN, START, day, load
from trend70_run import PERIODS
from verify_minute import require
from wave71_book import run
from wave71_history import WINDOWS, archive, verify
from wave71_rank import screen
from wave71_run import stats

STANDARD = {"base": {}, "stress": {"fee": 19, "slip": 5}}
MAIN = {**STANDARD, "delay": {"delay": 900}}
MINUTE = {"minute": {"bar": 60}, "minute_stress": {"bar": 60, "fee": 19, "slip": 5}}


def subset(data, specs, ranks, *limits):
    return [p for p in screen(data, specs, ranks, *limits) if p.kind == "B"]


def universes(root):
    check()
    data, specs, ranks = load(root / "inputs")
    history = root / "history"
    verify(history)
    plans = subset(data, specs, ranks)
    for window, (lo, hi) in PERIODS.items():
        yield window, plans, data, specs, lo, hi, MAIN
    for label, (start, end, _, _) in WINDOWS.items():
        a, r = archive(history, label, specs)
        lo, hi = day(start), day(end)
        yield label, subset(a, specs, r, lo, hi), a, specs, lo, hi, STANDARD
    yield "common", plans, data, specs, START, JOIN, STANDARD
    with np.load(history / "minutes.npz") as z:
        minutes = {s: (z[s], data[s][1]) for s in z.files}
    yield "common", plans, minutes, specs, START, JOIN, MINUTE


def metrics(book):
    rows = book.trades
    amounts, months = stats(book)

    def total(k):
        return sum(r[k] for r in rows)

    for name in (
        "flip",
        "close_flip",
        "accessible_flip",
        "active_loss",
        "shortfall",
        "close_back",
    ):
        amounts[name] = total(name)
    amounts["armed"] = sum(bool(x["active_at"]) for x in rows)
    amounts["adjusted"] = sum(bool(x["raised"]) for x in rows)
    amounts["trigger_miss"] = sum(x["shortfall"] > EPS for x in rows)
    amounts["flip_cost"] = -sum(x["net"] for x in rows if x["flip"])
    amounts["positive_close"] = sum(x["closed_peak"] > EPS for x in rows)
    amounts["positive_high"] = sum(x["peak"] > EPS for x in rows)
    amounts["positive_open"] = sum(x["post_open"] > EPS for x in rows)
    return amounts, months


def same(z, plan, x, data, rates, rule, hi):
    h = Protected(
        plan,
        rule,
        float(x["tickSz"]),
        tuple(z[k] for k in ("lots", "u", "risk", "nominal")),
    )
    a = data[0]
    i = a[:, 0].searchsorted(z["start"])
    for t in range(z["start"], hi, rule.bar):
        present = i < len(a) and a[i, 0] == t
        h.step(t, a[i] if present else None, rates.get(t, 0.0), t + rule.bar == hi)
        if h.tag:
            break
        i += int(present)
    require(h.start == z["start"] and h.e == z["fill"] and h.end <= z["end"])
    return h.ledger()


def compare(z, alt):
    gain = alt["net"] - z["net"]
    return {
        "s": z["s"],
        "m": z["m"],
        "side": z["side"],
        "t": z["t"],
        "start": z["start"],
        "end": alt["end"],
        "before": z["net"],
        "net": alt["net"],
        "gain": gain,
        "original_end": z["end"],
        "peak": z["peak"],
        "before_back": z["back"],
        "back": alt["back"],
        "original_close": z["closed_peak"],
        "initial": z["initial"],
        "new_loss": int(z["net"] >= -EPS and alt["net"] < -EPS),
        "worse": int(alt["net"] < -EPS and gain < -EPS),
        "improved": int(z["net"] < -EPS and gain > EPS),
        "saved": int(z["net"] < -EPS and alt["net"] >= -EPS),
        "lost_gain": max(0.0, -gain) if z["net"] > EPS else 0.0,
        "before_flip": z["flip"],
        "flip": alt["flip"],
        "tag": alt["tag"],
        "old_tag": z["tag"],
    }


def main(root, dest):
    dest.mkdir()
    tables = defaultdict(list)
    for window, plans, data, specs, lo, hi, modes in universes(root):
        known = {(p.t, p.s): p for p in plans}
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for mode, options in modes.items():
            for pol in POLICIES:
                key = {"window": window, "mode": mode, "policy": pol}
                rule = Protection(policy=pol, **options)
                book = run(
                    plans, data, specs, rates, rule, lo, hi, trade_type=Protected
                )
                info, months = metrics(book)
                if rule.bar == 60:
                    require(not info["gaps"] and not book.reasons["gap"])
                tables["accounts"].append({**key, **info})
                tables["months"].extend(
                    dict(**key, month=m, net=v) for m, v in months.items()
                )
                tables["trades"].extend({**key, **v} for v in book.trades)
                tables["orders"].extend(
                    {**key, "base": "", "nominal": "", "risk": "", "reserve": "", **v}
                    for v in book.log
                )
                if window in ("full", "recent"):
                    tables["days"].extend({**key, **v} for v in book.days)
                if pol == "original":
                    reference = book.trades
                    continue
                paired = []
                for z in reference:
                    s = z["s"]
                    alt = same(
                        z, known[z["t"], s], specs[s], data[s], rates[s], rule, hi
                    )
                    paired.append({**key, **compare(z, alt)})
                tables["paired"].extend(paired)
                summary = {**key, "n": len(paired)}
                for k in (
                    "before",
                    "net",
                    "gain",
                    "before_back",
                    "back",
                    "worse",
                    "new_loss",
                    "improved",
                    "saved",
                    "lost_gain",
                    "before_flip",
                    "flip",
                ):
                    summary[k] = sum(z[k] for z in paired)
                for k, flag in (("from_losers", -1), ("from_winners", 1)):
                    summary[k] = sum(
                        z["gain"] for z in paired if z["before"] * flag > EPS
                    )
                tables["attribution"].append(summary)
        print(window, ",".join(modes), flush=True)
    for name, rows in tables.items():
        export(dest / (name + ".csv"), rows)
    print({k: len(z) for k, z in tables.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
