"""Rebuild unchanged and two extra exit paths, checking early locks independently."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from chain_bank import audit, build
from compare import loadcsv
from legs_inputs import rates as near
from lock_guard import RULES
from payoff_study import ranking
from regime_study import replay
from verify_minute import require, same

ALL = ("reserve", "staged", *RULES)


def verify(e, a, f, trace):
    start, end = e["entry_time"], e["exit_end"]
    end = min(end - 60, e["first"] or end, e["trim"] or end)
    i, j = a[:, 0].searchsorted([start, end])
    bars = a[i:j]
    t = bars[:, 0] + 60
    d = e["side"]
    rates = f[(f[:, 0] > start - 28800) & (f[:, 0] < end)]
    charged = np.zeros(len(bars))
    reserve = np.zeros(len(bars))
    for ts, r in rates:
        if ts > start:
            k = (int(ts) - start) // 60
            charged[k] = d * r * bars[k, 1]
        if d * r > 0:
            window = (t % 3600 >= 2700) & (t > ts) & (t <= ts + 28800)
            reserve[window] = np.maximum(reserve[window], d * r)
    mark = (
        d * (bars[:, 4] - e["entry"])
        - 0.0019 * (e["entry"] + bars[:, 4])
        - np.maximum(charged.cumsum(), 0.0)
        - reserve * e["trigger_px"]
    )
    good = t[(bars[:, 5] > 0) & (mark >= 0.5 * e["unit"])]
    arm = int(good[0]) if len(good) else 0
    require(arm == e["arm_at"])
    activation = 0
    if arm and e["overlay"] == "instant":
        activation = arm
    elif arm:
        for b in np.flatnonzero((t % 300 == 0) & (t >= arm + 300)):
            if b < 10 or np.any(bars[b - 9 : b + 1, 5] <= 0):
                continue
            close = bars[b, 4]
            if d * (close - bars[b - 4, 1]) < 0 and all(
                d * close < d * px for px in bars[b - 9 : b - 4, 2 if d == -1 else 3]
            ):
                activation = int(t[b])
                break
    require(activation == e["activation"])
    require(not e["guard_at"] or 0 < activation <= e["guard_at"] <= end)
    if activation:
        active = [
            (at, stop)
            for at, left, old, stop, *_ in trace
            if at >= activation and left == 1
        ]
        require(active and active[0][0] == activation)
        paid = charged.cumsum()
        for at, stop in active:
            index = (at - start) // 60 - 1
            require(t[index] == at)
            available = (
                d * (stop - e["entry"])
                - 0.0019 * (stop + e["entry"])
                - max(0.0, paid[index])
            )
            require(
                available + 1e-10 * e["entry"]
                >= (reserve[index] + 0.0005) * e["trigger_px"]
            )
            if d * (stop - bars[index, 4]) >= 0:
                require(e["reason"] == "crossed_guard")
                k = a[:, 0].searchsorted(at)
                while a[k, 5] <= 0:
                    k += 1
                require(a[k, 0] + 60 == e["exit_end"])
                same(a[k, 1], e["final_px"])
        return len(active)
    return 0


def verify_all(src, out):
    events = json.loads((out / "events.json").read_text())
    rows = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    stats = Counter()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for k, base in events["staged"].items():
            r = rows[k]
            a, f = tape.prices(r["period"], r["symbol"])
            for policy in RULES:
                e = events[policy][k]
                trace = []
                if e["activation"]:
                    p = ranking(r, "floor")
                    check = replay(
                        p,
                        r,
                        tape.meta,
                        {p.symbol} if r["cohort"] == "D" else set(),
                        a,
                        near(f, p.end),
                        rule="reserve",
                        overlay=policy,
                        trace=trace,
                    )
                    require(e == check)
                stats[policy + "_barriers"] += verify(
                    dict(e, trigger_px=float(r["entry"])), a, f, trace
                )
                require(
                    e["entry"] == base["entry"]
                    and e["entry_time"] == base["entry_time"]
                    and e["exit_end"] <= base["exit_end"]
                )
                if not e["guard_at"]:
                    require(all(e[x] == v for x, v in base.items() if x != "overlay"))
                elif e["exit_end"] == base["exit_end"]:
                    require(e["side"] * (e["stop"] - base["stop"]) >= 0)
                stats[policy + "_armed"] += int(bool(e["arm_at"]))
                stats[policy + "_activated"] += int(bool(e["activation"]))
                stats[policy + "_changed"] += int(bool(e["guard_at"]))
                stats[policy + "_earlier"] += int(e["exit_end"] < base["exit_end"])
    return dict(stats)


if __name__ == "__main__":
    import sys

    src, out = map(Path, sys.argv[1:])
    build(src, out, rules=ALL)
    checks = audit(src, out, rules=ALL)
    checks.update(verify_all(src, out))
    (out / "audit.json").write_text(json.dumps(checks, indent=1))
    print(checks)
