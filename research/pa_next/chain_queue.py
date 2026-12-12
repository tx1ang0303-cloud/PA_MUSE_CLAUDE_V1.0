"""Counterfactual arrival-order checks at fixed pre-decision snapshots; no P&L credit."""

import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from account import choose
from admit import CheckCapacity
from allocation import quality
from balance_study import StudyTape
from chain_cash import Journal
from chain_study import FloorBudget, cost, load
from compare import export
from liquid_study import Delay
from queue_probe import arrivals
from verify_minute import require
from window_account import run


def prices(p, risk, bp):
    d = p.side
    entry = p.entry * (1 + d * 0.0005)
    stop = p.stop - d * 0.001 * p.entry
    half_qty = risk / (d * (p.entry - stop) + 0.0014 * (p.entry + stop)) / 2
    return tuple(
        half_qty * (d * (px - entry) - (entry + px) * bp / 10000)
        for px in (p.partial, p.target)
    )


def shock(p, margin, gap):
    d = p.side
    entry = p.entry * (1 + d * 0.0005)
    exit = p.stop - d * gap * p.entry
    return margin * (d * (entry - exit) + (entry + exit) * 0.0019) / (1.001 * p.entry)


def audit(r, plans, pending):
    a, b = plans[r["old"]], plans[r["new"]]
    require(
        a.end == b.end
        and quality(b) > quality(a) > 0
        and a.end <= r["start"] < r["ack"] < a.expiry
    )
    require(r["ack"] == r["start"] + 60)
    hit = lambda p: pending[p.key].hit or p.expiry
    require(min(hit(a), hit(b)) >= r["start"])
    require((hit(a) < r["ack"]) == (r["outcome"] == "uncertain"))
    if r["outcome"] == "confirmed":
        require(hit(b) >= r["ack"])
    for k in ("risk", "margin"):
        require(0 <= r[k] <= r["request_" + k] <= r["old_" + k])
    for gap in (0.01, 0.02):
        require(
            shock(a, r["old_margin"], gap) + 1e-10 >= shock(b, r["request_margin"], gap)
        )
    for bp in (7, 14, 19):
        before = prices(a, r["old_risk"], bp)
        after = prices(b, r["request_risk"], bp)
        require(all(y > x + 1e-8 and x > 0 for x, y in zip(before, after, strict=True)))
        if r["outcome"] == "confirmed":
            require(
                all(
                    y > x + 1e-8
                    for x, y in zip(before, prices(b, r["risk"], bp), strict=True)
                )
            )


def study(src, bank, out):
    out.mkdir()
    periods, pending, events, pools = load(src, bank)
    results = {}
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for pool in ("focus", "pooled"):
            seq, caps, guards = pools[pool]
            plans = {p.key: p for p in seq}
            delay = (CheckCapacity if pool == "focus" else Delay)([], None)
            for p in seq:
                a, _ = tape.prices(periods[p.key], p.symbol)
                i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
                delay.windows[p.key] = a[i:j]
            logs = []
            counts = Counter()

            def replay(now, block, held, cash, limits):
                if len({quality(p) for p in block if limits[p.key] > 0}) < 2:
                    return
                counts["batches"] += 1
                seen = {}
                for seed in range(30):
                    order = arrivals(block, seed)
                    key = tuple(p.key for p in order)
                    if key not in seen:
                        delay.log.clear()
                        final, sizes, swaps, c = choose(
                            now,
                            order,
                            held,
                            cash,
                            tape.meta,
                            "bounded",
                            limits,
                            input_order=True,
                            side_limits=guards,
                            delay=delay,
                            dual=True,
                            shock=True,
                        )
                        require(len(final) + len(held) <= 5)
                        require(len(swaps) == c.get("confirmed", 0))
                        for s in final:
                            require(
                                (pending[s.key].hit or s.request.plan.expiry)
                                >= s.request.checked_at
                            )
                        for row in delay.log:
                            audit(row, plans, pending)
                        seen[key] = delay.log.copy()
                    logs.extend(
                        dict(
                            seed=seed,
                            old_score=quality(plans[r["old"]]),
                            new_score=quality(plans[r["new"]]),
                            **r,
                        )
                        for r in seen[key]
                    )
                counts["orders_tried"] += len(seen)

            journal = Journal(tape, periods, 14)
            t, d, h, cnt = run(
                seq,
                tape.meta,
                caps,
                guards,
                pending,
                cost(events["staged"], 14),
                shock=True,
                budget=FloorBudget(),
                journal=journal,
                observe=replay,
            )
            export(out / (pool + ".csv"), logs)
            z = dict(
                counts,
                requests=len(logs),
                unique_pairs=len({(r["old"], r["new"]) for r in logs}),
                outcomes=Counter(r["outcome"] for r in logs),
                baseline_n=len(t),
                baseline_net=math.fsum(e["net"] for e in t),
                seeds=30,
            )
            print(pool, z, flush=True)
            results[pool] = z
    (out / "summary.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    import sys

    study(*map(Path, sys.argv[1:]))
