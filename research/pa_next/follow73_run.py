"""Independent slot-constrained accounts and controls on identical original fills."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export
from follow73_data import universes
from follow73_trade import ARMS, EPS, Follow, Timer
from verify_minute import require
from wave71_book import run
from wave71_run import stats


def metrics(book):
    totals, months = stats(book)
    z = book.trades
    for k in (
        "failure",
        "scheduled",
        "decision",
        "eligible",
        "active",
        "extended",
        "due",
        "flip",
        "held_longer",
    ):
        totals[k] = sum(bool(h[k]) for h in z)
    totals["missed"] = sum(h["miss"] > EPS for h in z)
    totals["miss_amount"] = sum(h["miss"] for h in z)
    totals["extended_loss"] = sum(bool(h["extended"]) and h["net"] < -EPS for h in z)
    totals["retained"] = sum(h["net"] for h in z if h["active"])
    return totals, months


def replay(z, p, x, data, rates, rule, hi):
    h = Follow(
        p,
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
    require(h.start == z["start"] and h.e == z["fill"])
    if rule.bar == 60:
        require(h.gaps == 0)
    return h.ledger()


def paired(z, r):
    gain = r["net"] - z["net"]
    return {
        "s": z["s"],
        "m": z["m"],
        "t": z["t"],
        "start": z["start"],
        "end": r["end"],
        "old_end": z["end"],
        "tag": r["tag"],
        "old_tag": z["tag"],
        "scheduled": r["scheduled"],
        "eligible": r["eligible"],
        "active": r["active"],
        "extended": r["extended"],
        "held_longer": r["held_longer"],
        "miss": r["miss"],
        "gate": r["gate"],
        "old_net": z["net"],
        "net": r["net"],
        "gain": gain,
        "before_back": z["back"],
        "back": r["back"],
        "old_flip": z["flip"],
        "flip": r["flip"],
        "lost": int(r["net"] < -EPS and z["net"] >= -EPS),
        "saved": int(z["net"] < -EPS and r["net"] >= -EPS),
        "worse": int(gain < -EPS and r["net"] < -EPS),
        "changed": int(abs(gain) > EPS),
        "winner_delta": gain if z["net"] > EPS else 0.0,
        "loser_delta": gain if z["net"] < -EPS else 0.0,
    }


def main(root, addon, dest):
    dest.mkdir()
    tables = defaultdict(list)
    for window, plans, data, specs, lo, hi, modes in universes(root, addon):
        lookup = {(p.t, p.s): p for p in plans}
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for mode, opts in modes.items():
            for arm in ARMS:
                key = {"window": window, "mode": mode, "arm": arm}
                rule = Timer(arm=arm, **opts)
                book = run(plans, data, specs, rates, rule, lo, hi, trade_type=Follow)
                info, months = metrics(book)
                if rule.bar == 60:
                    require(not info["gaps"] and not book.reasons["gap"])
                tables["accounts"].append({**key, "names": len(data), **info})
                tables["months"].extend(
                    dict(**key, month=m, net=v) for m, v in months.items()
                )
                tables["trades"].extend({**key, **z} for z in book.trades)
                tables["orders"].extend(
                    {**key, "base": "", "nominal": "", "risk": "", "reserve": "", **v}
                    for v in book.log
                )
                if window in ("full", "recent"):
                    tables["days"].extend({**key, **z} for z in book.days)
                if arm == "base":
                    refs = book.trades
                    continue
                batch = []
                for z in refs:
                    s = z["s"]
                    p = lookup[z["t"], s]
                    # Up to the first event that differs, the path is identical.
                    # Eligibility on the common path suffices to skip unaffected trades.
                    relevant = (arm in ("fail", "both") and z["failure"]) or (
                        arm != "fail" and z["eligible"]
                    )
                    alt = (
                        replay(z, p, specs[s], data[s], rates[s], rule, hi)
                        if relevant
                        else z
                    )
                    batch.append({**key, **paired(z, alt)})
                tables["paired"].extend(batch)
                summary = dict(**key, n=len(batch))
                for k in (
                    "old_net",
                    "net",
                    "gain",
                    "before_back",
                    "back",
                    "old_flip",
                    "flip",
                    "lost",
                    "saved",
                    "worse",
                    "changed",
                    "winner_delta",
                    "loser_delta",
                ):
                    summary[k] = sum(v[k] for v in batch)
                tables["attribution"].append(summary)
        print(window, ",".join(modes), flush=True)
    for name, seq in tables.items():
        export(dest / (name + ".csv"), seq)
    print({k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
