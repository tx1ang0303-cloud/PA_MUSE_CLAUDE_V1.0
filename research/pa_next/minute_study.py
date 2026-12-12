"""Joint account study. Order book is synthetic. Never connect a private account."""

import argparse
import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from account import run
from allocation import quality
from archive import HERE
from compare import export, loadcsv
from evidence import assess, paired, stats
from minute import walk
from prepare import universe
from structure import Plan, project
from swap_audit import compare_pairs
from waves import END, signals


def prior(old, specs):
    plans = []
    classic = {}
    for key in ("core60", "extra60"):
        folder = old / key
        lookup = {
            (e["symbol"], int(e["signal"])): e for e in loadcsv(folder / "events.csv")
        }
        for item in json.loads((folder / "plans.json").read_text()):
            p = Plan(**item)
            if p.end >= END or quality(p) == 0:
                continue
            half = project(
                (p.entry + p.target) / 2, float(specs[p.symbol]["tickSz"]), p.side == 1
            )
            plans.append((p, half))
            classic[p.key] = lookup.get((p.symbol, p.end))
    return plans, classic


def run_all(cache, dest, old=None):
    dest.mkdir(parents=True, exist_ok=False)
    specs = json.loads((HERE / "products.json").read_text())
    pool = universe()
    checks = json.loads((cache / "checks.json").read_text())
    if (
        len(checks) != 84
        or {r["symbol"] for r in checks} != set(pool)
        or any(not r["coverage_end"] or r["max_fee_gap"] > 28800 for r in checks)
    ):
        raise ValueError("coverage")
    minutes = {}
    rates = {}
    candidates = []
    for s, (_, market) in pool.items():
        minutes[s] = np.load(cache / (s + ".npy"), mmap_mode="r", allow_pickle=False)
        with np.load(cache / (s + ".npz"), allow_pickle=False) as f:
            rates[s] = {int(t): float(v) for t, v in f["funding"]}
            candidates.extend(signals(f["bars"], s, market, specs[s]))
    summary = {}

    def experiment(name, items, classic=None):
        orders = sorted([p for p, _ in items], key=lambda p: (p.end, p.symbol))
        by_key = {p.key: (p, h) for p, h in items}
        if len(by_key) != len(orders):
            raise ValueError("duplicate")
        export(
            dest / (name + "_plans.csv"),
            [dict(asdict(p), half=by_key[p.key][1], grade=quality(p)) for p in orders],
        )

        @lru_cache(maxsize=None)
        def payoff(key, mode):
            p, h = by_key[key]
            a = minutes[p.symbol]
            lo = a[:, 0].searchsorted(p.end)
            hi = a[:, 0].searchsorted(p.end + 86400 + 3600)
            e = walk(
                p,
                h,
                float(specs[p.symbol]["tickSz"]),
                np.asarray(a[lo:hi]).tolist(),
                rates[p.symbol],
                mode,
                owner="system",
            )
            if e:
                e["pool"] = pool[p.symbol][0]
            return e

        print(name, len(orders), "candidate plans", flush=True)
        modes = [("fixed", "batch"), ("guard", "batch")]
        if classic is None:
            modes.extend(
                [
                    ("split", "batch"),
                    ("guard", "fifo"),
                    ("guard", "replace"),
                    ("guard", "bounded"),
                ]
            )
        for mode, policy in modes:
            label = name + "_" + mode + "_" + policy
            rows, d, changes, counts = run(
                orders, specs, lambda p: payoff(p.key, mode), policy
            )
            summary[label] = dict(account=counts, **assess(rows))
            export(dest / (label + ".csv"), rows)
            export(dest / (label + "_decisions.csv"), d)
            if policy in ("replace", "bounded"):
                export(dest / (label + "_changes.csv"), changes)
            if policy == "replace":
                summary["swap_pairs"], pairs = compare_pairs(changes, d, payoff)
                export(dest / "swap_pairs.csv", pairs)
            if name == "new" and mode == "fixed":
                summary["same_entries"] = paired(
                    rows, ["fixed", "split", "guard"], payoff
                )
            if classic is not None and mode == "fixed":
                matched = [(r, classic[r["key"]]) for r in rows if classic[r["key"]]]
                pairs = []
                for r, v in matched:
                    old_net = (
                        float(v["net_r"])
                        * abs(float(v["entry"]) - float(v["stop"]))
                        / r["unit"]
                    )
                    pairs.append(
                        dict(
                            key=r["key"],
                            old_r=old_net,
                            minute_r=r["net_r"],
                            old_ambiguous=int(v["ambiguous"]),
                            minute_ambiguous=r["ambiguous"],
                            delta=r["net_r"] - old_net,
                        )
                    )
                export(dest / "resolution.csv", pairs)
                summary["resolution"] = dict(
                    n=len(pairs),
                    old=sum(r["old_r"] for r in pairs),
                    new=sum(r["minute_r"] for r in pairs),
                    old_ambiguous=sum(r["old_ambiguous"] for r in pairs),
                    new_ambiguous=sum(r["minute_ambiguous"] for r in pairs),
                    fill_changed=sum(
                        bool(classic[r["key"]]) != bool(r["filled"]) for r in d
                    ),
                )
            print(
                label,
                len(rows),
                counts["peak_slots"],
                round(stats(rows).get("net", 0), 3),
                flush=True,
            )

    experiment("new", candidates)
    if old:
        experiment("prior", *prior(old, specs))
    (dest / "results.json").write_text(
        json.dumps(summary, indent=1, allow_nan=False), encoding="utf8"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("cache", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--prior", type=Path)
    x = a.parse_args()
    run_all(x.cache, x.out, x.prior)
