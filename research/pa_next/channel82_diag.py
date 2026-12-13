"""Outcomes on unchanged control fills. No signal imports from this file."""

from collections import defaultdict
from math import fsum

import numpy as np

from trend70_data import date
from verify_minute import require
from wave71_audit import close


def shuffle(rows, seed=82, draws=20000):
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for r in rows:
        groups[r["market"], date(int(r["start"]))[:7], r["side"]].append(r)
    results = np.zeros(draws)
    varied = 0
    possible = 0
    for k in sorted(groups):
        segment = groups[k]
        net = np.array([float(x["old"]) for x in segment])
        n = sum(int(r["excluded"]) for r in segment)
        if n == 0:
            continue
        if n == len(net):
            results -= net.sum()
            continue
        varied += n
        possible += len(net)
        # Sampling without replacement in each stratum, independently by row.
        key = rng.random((draws, len(net)))
        idx = np.argpartition(key, n - 1, axis=1)[:, :n]
        results -= net[idx].sum(axis=1)
    actual = -fsum(float(x["old"]) for x in rows if int(x["excluded"]))
    low, mid, high = np.percentile(results, [2.5, 50, 97.5])
    return {
        "actual": actual,
        "movable": varied,
        "choices": possible,
        "low": low,
        "median": mid,
        "high": high,
        "fraction_at_least": float(np.mean(results >= actual - 1e-8)),
    }


def summarize(key, a, b, decision, change, impact):
    before = {(r["s"], int(r["t"])): r for r in a}
    after = {(r["s"], int(r["t"])): r for r in b}
    require(len(before) == len(a) and len(after) == len(b))
    path = []
    ids = set()
    for x in change:
        k = x["s"], int(x["origin"])
        require(k not in ids)
        ids.add(k)
        old, new = before.get(k), after.get(k)
        closed = not decision[k]
        require(int(x["excluded"]) == closed and not (closed and new))
        if old and new:
            require(old["start"] == new["start"] and old["fill"] == new["fill"])
        u = float(old["net"]) if old else 0
        v = float(new["net"]) if new else 0
        close(u, float(x["old"]))
        close(v, float(x["new"]))
        close(v - u, float(x["diff"]))
        require(
            x["group"] == ("common" if old and new else "omitted" if old else "added")
        )
        if old:
            path.append(
                dict(
                    **key,
                    market=old["m"],
                    start=old["start"],
                    s=k[0],
                    side=old["side"],
                    old=u,
                    excluded=int(closed),
                    stage="later" if int(old["be"]) else "before",
                    back=float(old["back"]),
                )
            )
    require(ids == before.keys() | after.keys())
    blocked = [r for r in path if r["excluded"]]
    wins = fsum(max(r["old"], 0) for r in blocked)
    saved = fsum(-min(r["old"], 0) for r in blocked)
    close(wins, float(impact["forgone"]))
    close(saved, float(impact["avoided"]))
    close(saved - wins, float(impact["fixed_gain"]))
    close(float(impact["gain"]), fsum(float(x["diff"]) for x in change))
    close(float(impact["gain"]), float(impact["other"]) + saved - wins)
    require(int(impact["filtered"]) == len(blocked))
    worse = sum(
        x["group"] == "common" and float(x["old"]) < -1e-8 and float(x["diff"]) < -1e-8
        for x in change
    )
    new_loss = sum(float(x["new"]) < -1e-8 and float(x["old"]) >= -1e-8 for x in change)
    require(
        worse == int(impact["worse"])
        and new_loss == int(impact["lost"]) + int(impact["new_loss"])
    )
    return path


def breakdown(key, rows):
    for m in ("all", "crypto", "stock"):
        for stage in ("all", "before", "later"):
            subset = [
                x
                for x in rows
                if (m == "all" or x["market"] == m)
                and (stage == "all" or x["stage"] == stage)
            ]
            drop = [x for x in subset if x["excluded"]]
            yield dict(
                **key,
                market=m,
                stage=stage,
                fills=len(subset),
                filtered=len(drop),
                old=fsum(x["old"] for x in subset),
                avoided=-fsum(min(x["old"], 0) for x in drop),
                missed=fsum(max(x["old"], 0) for x in drop),
                fixed=-fsum(x["old"] for x in drop),
                back_removed=fsum(x["back"] for x in drop),
            )
