"""Historical ledger, protected simultaneous slots and separate transfer checks."""

import argparse
import json
import math
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from account import run
from archive import HERE, utc
from compare import export
from evidence import stats
from minute import walk
from prepare import universe
from swing_setup import dates, plan_pair
from verify_minute import audit


def weekly(rows, start, stop):
    # Calendar blocks include simultaneous trades and empty periods, no trade permutation.
    period = 7 * 86400
    n = math.ceil((stop - start) / period)
    x = np.zeros((n, 2))
    for r in rows:
        if not start <= r["signal"] < stop:
            raise ValueError("unexpected time")
        x[(r["signal"] - start) // period] += [r["net"], r["stress"]]
    rng = np.random.default_rng(1729)
    boot = x[rng.integers(n, size=(10000, n))].sum(axis=1)
    return dict(
        weeks=n,
        profitable=int((x[:, 0] > 0).sum()),
        interval=np.quantile(boot[:, 0], [0.025, 0.975]).tolist(),
        stress_interval=np.quantile(boot[:, 1], [0.025, 0.975]).tolist(),
    )


def measures(rows):
    m = stats(rows)
    if rows:
        for name in ["gross", "cost", "carry", "giveback"]:
            m[name] = math.fsum(r[name + "_r"] * r["risk"] for r in rows)
        m["peak_to_red_ratio"] = (
            m["red"] / m["peak_positive"] if m["peak_positive"] else None
        )
    return m


def sections(rows, cohort):
    year = 2025 if cohort == "earlier" else 2026
    left, right = dates(year)
    cuts = (
        [utc("2025-07-01") // 1000]
        if year == 2025
        else [utc(f"2026-{m:02d}-01") // 1000 for m in (5, 7, 9)]
    )
    labels = ["total"]
    output = {"total": measures(rows)}
    blocks = [left, *cuts, right]
    for i, (a, b) in enumerate(zip(blocks, blocks[1:])):
        name = f"b{i + 1}"
        output[name] = measures([r for r in rows if a <= r["signal"] < b])
        labels.append(name)
    for market in ("crypto", "stock"):
        if market == "stock" and year == 2025:
            continue
        output[market] = measures([e for e in rows if e["market"] == market])
        labels.append(market)
    if cohort == "earlier":
        output["total"].update(weekly(rows, left, right))
    if cohort == "combined":
        unseen = [r for r in rows if r["unseen"]]
        output["new_equity"] = measures(unseen)
        output["new_equity"].update(weekly(unseen, left, right))
        labels.append("new_equity")
    for category in ("sweep", "continuation"):
        output[category] = measures([e for e in rows if e["family"] == category])
    failures = [k for k in labels if not passes(output[k])]
    return output, failures


def passes(m):
    if m["n"] < 30 or m["net"] <= 0 or m["stress"] <= 0 or m["missing"] > 0:
        return False
    if "interval" in m and min(m["interval"][0], m["stress_interval"][0]) <= 0:
        return False
    return True


def minute_slice(a, start):
    i = int(a[:, 0].searchsorted(start))
    for j in range(i, min(i + 74 * 60, len(a)), 60):
        yield from a[j : j + 60].tolist()


def cash_cap(a, stamp):
    # All 15 observations end at or before the decision. None is the entry minute.
    i = int(a[:, 0].searchsorted(stamp))
    if i < 15:
        return 0.0
    z = a[i - 15 : i]
    if not np.array_equal(z[:, 0], stamp - 60 * np.arange(15, 0, -1)):
        return 0.0
    vol = z[:, 5]
    if (
        not np.isfinite(vol).all()
        or np.min(vol) < 0
        or vol[-1] <= 0
        or np.count_nonzero(vol) < 12
    ):
        return 0.0
    return float(np.median(vol) * 0.1)


def check_volume(rows, minutes, specs):
    for r in rows:
        a = minutes[r["symbol"]]
        v = a[a[:, 0].searchsorted(r["entry_time"]), 5]
        amount = r["qty"] * float(specs[r["symbol"]]["ctVal"]) * r["entry"]
        r["participation"] = float(amount / v)
    return dict(
        insufficient=sum(r["participation"] > 1 for r in rows),
        above_tenth=sum(r["participation"] > 0.10 for r in rows),
        max_share=max((r["participation"] for r in rows), default=0),
    )


def history(cache, symbol):
    a = np.load(cache / (symbol + ".npy"), mmap_mode="r", allow_pickle=False)
    with np.load(cache / (symbol + ".npz"), allow_pickle=False) as d:
        b = d["bars"]
        f = d["funding"]
    if (
        f[0, 0] - a[0, 0] > 28800
        or a[-1, 0] - f[-1, 0] > 28800
        or np.diff(f[:, 0]).max() > 28800
        or not (np.diff(f[:, 0]) > 0).all()
        or not (np.diff(a[:, 0]) > 0).all()
    ):
        raise ValueError("bad history " + symbol)
    return a, b, {int(t): float(rate) for t, rate in f}


def study(base, early, extra, dest):
    dest.mkdir(parents=True, exist_ok=False)
    extra_specs = json.loads((HERE / "confirmation.json").read_text())
    specs = json.loads((HERE / "products.json").read_text()) | extra_specs
    sectors = universe() | {s: ("unseen", "stock") for s in extra_specs}
    results = {}
    checks = {}
    for year in (2026, 2025):
        books = {"limit": {}, "stop": {}}
        minutes = {}
        rates = {}
        for s, (which, m) in sectors.items():
            if year == 2025 and m == "stock":
                continue
            cache = early if year == 2025 else extra if which == "unseen" else base
            minutes[s], bars, rates[s] = history(cache, s)
            for g in plan_pair(s, m, specs[s], year, bars):
                if g.plan.key in books[g.kind]:
                    raise ValueError("duplicate plan")
                books[g.kind][g.plan.key] = g

        @lru_cache(maxsize=None)
        def replay(k, which, mode, protected=False):
            g = books[which][k]
            p = g.plan
            s = p.symbol
            e = walk(
                p,
                g.first,
                float(specs[s]["tickSz"]),
                minute_slice(minutes[s], p.end),
                rates[s],
                mode,
                owner="system",
                order="capped" if protected and which == "stop" else which,
                hours=72,
            )
            if e:
                e.update(
                    family="sweep" if g.sweep else "continuation",
                    unseen=int(s in extra_specs),
                )
            return e

        for kind in ("limit", "stop"):
            candidates = sorted(
                books[kind].values(), key=lambda g: (g.plan.end, g.plan.symbol)
            )
            caps = {
                g.plan.key: cash_cap(minutes[g.plan.symbol], g.plan.end)
                for g in candidates
            }
            export(
                dest / f"signals_{year}_{kind}.csv",
                [
                    dict(
                        asdict(g.plan),
                        first=g.first,
                        pivot=g.pivot_level,
                        sweep=int(g.sweep),
                    )
                    for g in candidates
                ],
            )
            for cohort in ["earlier"] if year == 2025 else ["known", "combined"]:
                plans = [
                    g.plan
                    for g in candidates
                    if cohort != "known" or g.plan.symbol not in extra_specs
                ]
                for mode in ("swing", "fixed", "protected"):
                    protected = mode == "protected"
                    label = f"{cohort}_{kind}_{mode}_bounded"
                    rows, d, swaps, counts = run(
                        plans,
                        specs,
                        lambda p: replay(
                            p.key, kind, "swing" if protected else mode, protected
                        ),
                        "bounded",
                        caps=caps if protected else None,
                    )
                    volume = check_volume(rows, minutes, specs)
                    if protected and any(
                        x["margin"] > caps[x["key"]] + 1e-8 for x in d
                    ):
                        raise AssertionError("liquidity budget")
                    export(dest / (label + ".csv"), rows)
                    export(dest / (label + "_decisions.csv"), d)
                    export(dest / (label + "_changes.csv"), swaps)
                    summary, failed = sections(rows, cohort)
                    info = dict(
                        account=counts, sections=summary, failed=failed, volume=volume
                    )
                    if mode == "fixed":
                        # Same entry and quantity; do not recycle capacity released by partials.
                        paired = []
                        for row in rows:
                            e = replay(row["key"], kind, "swing")
                            if (
                                not e
                                or e["entry_time"] != row["entry_time"]
                                or e["entry"] != row["entry"]
                                or e["exit_end"] > row["exit_end"]
                            ):
                                raise AssertionError("paired path")
                            paired.append(
                                dict(
                                    e,
                                    net=e["net_r"] * row["risk"],
                                    stress=e["stress_r"] * row["risk"],
                                    risk=row["risk"],
                                )
                            )
                        info["same_entries_swing"] = measures(paired)
                    results[label] = info
                    checks[label] = audit(dest, label, info, specs)
                    print(
                        label,
                        len(plans),
                        len(rows),
                        round(summary["total"]["net"], 2),
                        round(summary["total"]["stress"], 2),
                        flush=True,
                    )
        replay.cache_clear()
    result = {
        cohort: results[cohort + "_limit_swing_bounded"]["failed"]
        for cohort in ("known", "combined", "earlier")
    }
    (dest / "report.json").write_text(
        json.dumps(
            dict(primary_failures=result, results=results, checks=checks),
            indent=1,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("base", "earlier", "new_stocks", "dest"):
        p.add_argument(n, type=Path)
    args = p.parse_args()
    study(args.base, args.earlier, args.new_stocks, args.dest)
