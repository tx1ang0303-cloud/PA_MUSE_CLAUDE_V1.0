"""Independent ledger and lot reconstruction, truncation and leave-one-out tests."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D
from itertools import groupby
from math import fsum
from pathlib import Path

from account import day
from attempt_run import inventory
from balance_study import StudyTape
from basis_drop import removal_sets, winners
from basis_study import PANELS, source
from chain_study import iso
from clock_study import POOLS
from compare import export, loadcsv
from quota_stream import manifest
from quota_study import inputs, trial
from room_transfer import ORIGINS
from runner_ledger import CASES, Valuation
from runner_paths import load
from step_study import origin
from verify_minute import require, same


def schedule_events(tape, e, qty, events):
    # Independent affine representation: gross less per-side turnover cost and stop cost.
    face = float(tape.meta[e["symbol"]]["ctVal"])
    d = e["side"]
    q = qty * face
    a, b = e["entry_time"], e["exit_end"]
    half = e["first"] or e["trim"]
    px = e["entry"]
    events[a + 60].append((0.0, q * px, 0.0))
    m, f = tape.prices("range", e["symbol"])
    for stamp, rate in f[
        f[:, 0].searchsorted(a, side="right") : f[:, 0].searchsorted(b)
    ]:
        i = m[:, 0].searchsorted(stamp)
        require(m[i, 0] == stamp)
        open_qty = q / 2 if half and half < stamp else q
        events[int(stamp) + 60].append((-open_qty * d * rate * m[i, 1], 0.0, 0.0))
    if half:
        q /= 2
        close = e["half"] if e["first"] else e["trim_px"]
        events[half + 60].append((q * d * (close - px), q * close, 0.0))
    close = e["final_px"]
    events[b].append(
        (
            q * d * (close - px),
            q * close,
            q * close if e["reason"] in ("stop", "gap_stop", "crossed_guard") else 0.0,
        )
    )


def available(path, fee, extra, used):
    value = peak = opening = 500.0
    prev = None
    locked = False
    for t, cumulative in path:
        if day(t) != prev:
            opening = value
            prev = day(t)
            locked = False
        gross, notional, stop = cumulative
        value = 500 + gross - (notional * fee + stop * extra) / 10000
        peak = max(peak, value)
        locked |= value <= 0.9925 * opening
    floor = (500 + peak) / 2.0 if peak > 500 else 493.75
    return (
        0.0 if locked else max(0.0, min(0.0125 * value, value - floor) - used),
        value,
        peak,
    )


def witness(path, used, limit):
    # Pick a diagonal fee at which a crossed high is positive but smaller
    # than the proposed risk. No future labels or returns enter the proof.
    require(
        limit > 0
        and available(path, 7, 0, used)[2] > 500 >= available(path, 19, 5, used)[2]
    )
    lower = 0.0
    upper = 1.0
    for _ in range(52):
        mid = (lower + upper) * 0.5
        if available(path, 7 + 12 * mid, 5 * mid, used)[2] > 500:
            lower = mid
        else:
            upper = mid
    for i in range(1, 47):
        t = lower * (1 - 2.0 ** (-i))
        a, b = 7 + 12 * t, 5 * t
        cap, cash, peak = available(path, a, b, used)
        if peak > 500 and cap < limit - 1e-10:
            return {"fee": a, "extra": b, "room": cap, "peak": peak, "balance": cash}
    raise AssertionError("unresolved fee crossover")


def stress(p, spec, qty):
    q = qty * float(spec["ctVal"])
    start = p.entry * (1 + p.side * 0.0005)
    end = p.stop - p.entry * p.side * 0.02
    return q * (p.side * (start - end) + 0.0019 * (start + end))


def check_state(db, book, state):
    path = []
    future = defaultdict(list)
    active = {}
    sums = (0.0, 0.0, 0.0)
    mixed = blocked = conflict = 0
    examples = []
    for t, group in groupby(state.rows, key=lambda r: r["stamp"]):
        rows = list(group)
        for stamp in sorted(s for s in future if s <= t):
            sums = tuple(fsum(v) for v in zip(sums, *future.pop(stamp), strict=True))
            path.append((stamp, sums))
        path.append((t, sums))
        active = {k: v for k, v in active.items() if v[0] > t}
        used = fsum(v[1] for v in active.values())
        cases = {c: available(path, *c, used) for c in CASES}
        slack = min(z[0] for z in cases.values())
        cross = cases[7, 0][2] > 500 >= cases[19, 5][2]
        mixed += int(cross)
        placed = 0.0
        for r in rows:
            k = r["key"]
            p = db.plans[k]
            spec = book.tape.meta[p.symbol]
            require(t == p.end and bool(r["mixed"]) == cross)
            same(used, r["used"])
            same(slack, r["discrete"])
            same(r["slack"], 0.0 if cross and r["guard"] else slack)
            half = D(str(r["pair"])) / 2
            lot, low = D(spec["lotSz"]), D(spec["minSz"])
            require(half % lot == 0 and half >= low > half - lot)
            minimum = stress(p, spec, r["pair"])
            same(minimum, r["pair_risk"])
            q = r["qty"]
            if not q:
                blocked += int(
                    cross
                    and r["guard"]
                    and minimum <= slack
                    and r["ceiling"] * r["rate"] >= minimum
                )
                continue
            require(
                k not in active and D(str(q)) / 2 >= low and (D(str(q)) / 2) % lot == 0
            )
            risk = stress(p, spec, q)
            same(risk, r["risk"])
            require(risk <= slack / min(5 - r["held"], len(rows)) + 1e-8)
            placed += risk
            if k in state.fills:
                e = book.bank["halves"][k]
                until = e["exit_end"]
                schedule_events(book.tape, e, q, future)
            else:
                until = db.pending[k].release
            active[k] = (until, risk)
        require(placed <= slack + 1e-8 and len(active) <= 5)
        if cross and placed:
            require(not rows[0]["guard"])
            examples.append(dict(stamp=t, limit=placed, **witness(path, used, placed)))
            conflict += 1
        if not cross:
            same(slack, cases[19, 5][0])
    for stamp in sorted(future):
        sums = tuple(fsum(v) for v in zip(sums, *future[stamp], strict=True))
        path.append((stamp, sums))
    for c, z in state.books.items():
        _, value, peak = available(path, *c, 0.0)
        same(value, z.cash)
        same(peak, z.high)
    return {
        "batches": len({x["stamp"] for x in state.rows}),
        "mixed": mixed,
        "blocked": blocked,
        "conflict": conflict,
    }, examples


def play(db, book, seq, keep, start):
    return {a: (out, state) for a, out, state in trial(db, book, seq, keep, start)}


def omission(db, book, seq, keep, full, pool):
    keys = {p.key for p in seq}
    top = {a: winners(r[0][14, 0]) for a, r in full.items()}
    for kind, name, omit in removal_sets(
        db, keys, {v for v in top.values() if len(v) == 2}
    ):
        result = (
            play(
                db, book, [p for p in seq if p.key not in omit], keep - omit, ORIGINS[0]
            )
            if omit
            else full
        )
        for arm, (out, _) in result.items():
            for case, x in out.items():
                require(omit.isdisjoint(x.bids))
                ref = result["prior"][0][case]
                more = sum(
                    v["net"] < min(0.0, ref.tx.get(k, {}).get("net", 0.0)) - 1e-8
                    for k, v in x.tx.items()
                )
                yield dict(
                    pool=pool,
                    arm=arm,
                    kind=kind,
                    name=name,
                    fee=case[0],
                    extra=case[1],
                    own=int(kind == "pair" and set(top[arm]) == omit),
                    larger=more,
                    **x.v,
                )


def work(root, paths, fit, study, panel):
    db, folder = source(root, panel)
    rows = loadcsv(fit / "calls.csv")
    tables = defaultdict(list)
    saved = {
        (x["pool"], x["arm"], x["start"], int(x["fee"]), int(x["extra"])): x
        for x in loadcsv(study / "accounts.csv")
        if x["panel"] == panel
    }
    with StudyTape(folder) as tape:
        book = Valuation(tape, load(paths))
        for pool in POOLS:
            starts, _ = origin("both", pool, ORIGINS)
            for i, t in enumerate(starts):
                seq, keep = inputs(db, rows, panel, pool, t)
                full = play(db, book, seq, keep, t)
                for arm, (out, state) in full.items():
                    for case, x in out.items():
                        item = saved.pop((pool, arm, iso(t), *case))
                        for k, v in x.v.items():
                            same(item[k], v)
                    if state is None:
                        continue
                    tag = {"panel": panel, "pool": pool, "arm": arm, "start": iso(t)}
                    summary, violations = check_state(db, book, state)
                    tables["checks"].append(dict(**tag, **summary))
                    for z in violations:
                        require(arm == "shared_cash")
                        # Compare the same timestamp across old and guarded order streams.
                        for u in state.rows:
                            if u["stamp"] != z["stamp"] or not u["qty"]:
                                continue
                            k = u["key"]
                            protected = full["band_shadow"][1]
                            require(k not in protected.bids)
                            tables["counter"].append(
                                dict(
                                    **tag,
                                    **z,
                                    key=k,
                                    qty=u["qty"],
                                    prior_guarded=int(k in full["stream"][1].bids),
                                    new_guarded=int(k in full["band_stream"][1].bids),
                                    risk=u["risk"],
                                )
                            )
                if i:
                    continue
                cuts = sorted({p.end for p in seq})
                for end in cuts[:: max(len(cuts) // 3, 1)]:
                    prefix = play(db, book, [p for p in seq if p.end <= end], keep, t)
                    for arm, (out, state) in prefix.items():
                        ref, trace = full[arm]
                        if trace:
                            require(
                                state.rows
                                == [r for r in trace.rows if r["stamp"] <= end]
                            )
                        for case, x in out.items():
                            require(
                                x.bids
                                == {
                                    k: v
                                    for k, v in ref[case].bids.items()
                                    if v[0] <= end
                                }
                            )
                        tables["prefix"].append(
                            {
                                "panel": panel,
                                "pool": pool,
                                "t": end,
                                "arm": arm,
                                "orders": len(out[14, 0].bids),
                            }
                        )
                if panel == "ny" and pool != "recent":
                    tables["deletion"].extend(omission(db, book, seq, keep, full, pool))
    require(not saved)
    print(panel, len(tables["checks"]), flush=True)
    return dict(tables)


def run(root, paths, fit, study, dest, expected=None):
    manifest()
    dest.mkdir()
    tables = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4) as workers:
        jobs = [workers.submit(work, root, paths, fit, study, p) for p in PANELS]
        for job in jobs:
            for name, z in job.result().items():
                tables[name].extend(z)
    for name, z in sorted(tables.items()):
        if z:
            export(dest / (name + ".csv"), z)
        print(name, len(z))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
