"""Offline PA38. Identical arrival, sizing and exit controls across session hypotheses."""

import sys
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analog_queue import compare
from analog_study import run_one, stock
from archive import utc
from balance_study import StudyTape
from compare import export, loadcsv
from legs_inputs import rates
from liquid_study import limit
from path_study import evidence
from payoff_study import ranking
from regime_study import replay
from retest_study import reservation
from safety import exposure
from session_setup import SAMPLES, WINDOWS
from verify_minute import require

MODES = ("plain", "zero", "early", "wait15", "wait30", "bounce")
FAMILIES = ("hold", "fade", "counter")
RULES = {
    "all": (FAMILIES, "plain"),
    "aligned": (FAMILIES[:2], "plain"),
    **{m: ((m,), "plain") for m in FAMILIES},
    "zero": (FAMILIES[:2], "zero"),
    "early": (FAMILIES[:2], "early"),
    "wait15": (FAMILIES[:2], "wait15"),
    "wait30": (FAMILIES[:2], "wait30"),
    "bounce": (FAMILIES[:2], "bounce"),
}
QUEUE = ("all", "aligned")
STOCK = ("late", "transfer")


def baseline(label):
    return (
        "aligned" if label in ("zero", "early", "wait15", "wait30", "bounce") else "all"
    )


def starts(n):
    start, end = WINDOWS[n]
    return [start] + [
        t
        for y in range(2022, 2027)
        for m in range(1, 13)
        if start < (t := utc(f"{y}-{m:02d}-01") // 1000) < end
    ]


def build(tape, src, *, rows=None, modes=MODES):
    waves = ("swing_stop", "adaptive")
    require("plain" in modes and set(modes) <= set(MODES) | {"bar", "pair", *waves})
    plans = {}
    table = {}
    pending = {}
    events = {m: {} for m in modes}
    windows = {}
    seen = set()
    for row in loadcsv(src / "signals.csv") if rows is None else rows:
        r = dict(row)
        if not int(r["coverage"]):
            continue
        p = ranking(r, "floor")
        n = r["period"]
        k = p.key
        s = p.symbol
        require((s, p.end) not in seen and p.end < WINDOWS[n][1])
        seen.add((s, p.end))
        a, f = tape.prices(n, s)
        w = a[slice(*a[:, 0].searchsorted([p.end - 900, p.expiry]))]
        require(np.array_equal(w[:, 0], np.arange(p.end - 900, p.expiry, 60)))
        if limit(w[:15], p.end) < 90:
            continue
        plans[k] = p
        r.update(sample=n, source=r["family"])
        table[k] = r
        windows[k] = w
        z, arm = reservation(p, w, False)
        pending[k] = z
        require(z.cap >= 90 and arm == p.end)
        if not z.hit:
            continue
        for m in modes:
            e = replay(
                p,
                r,
                tape.meta,
                set(),
                a,
                rates(f, p.end),
                rule="reserve",
                overlay="staged",
                not_before=arm,
                net_guard=m
                if m in waves
                else "trail"
                if m == "early"
                else "bar"
                if m in ("bar", "pair")
                else None,
                entry_test="exact" if m == "zero" else None,
                wait_minutes=15
                if m in ("bounce", "pair", *waves)
                else int(m[4:])
                if m.startswith("wait")
                else None,
                take_bounce=m in ("bounce", "pair", *waves),
            )
            if e:
                require(
                    e["entry_time"] == z.hit
                    and not e["missing"]
                    and p.side * (e["stop"] - p.stop) >= 0
                    and e["exit_end"] <= WINDOWS[n][1]
                )
                events[m][k] = e
    for m in modes:
        if m == "zero":
            require(events[m].keys() <= events["plain"].keys())
        else:
            require(events[m].keys() == events["plain"].keys())
    return SimpleNamespace(
        plans=plans,
        table=table,
        windows=windows,
        events=events,
        pending=pending,
        states={m: pending for m in modes},
        arm={(k, m): p.end for k, p in plans.items() for m in modes},
        series={k: r["period"] for k, r in table.items()},
        caps={k: v.cap for k, v in pending.items()},
        guards={
            (p.end, *exposure(p.market, p.symbol, p.side)): 2 for p in plans.values()
        },
        bounds=WINDOWS,
        rollover=True,
        starts=starts,
    )


def select(db, n, label):
    families, m = RULES[label]
    seq = [
        p
        for k, p in db.plans.items()
        if db.table[k]["period"] == n and db.table[k]["family"] in families
    ]
    return SimpleNamespace(
        seq=seq,
        modes={p.key: m for p in seq},
        entries={p.key: db.events[m][p.key] for p in seq if p.key in db.events[m]},
        pending=db.pending,
        rank=None,
    )


def run(src, out, actions):
    out.mkdir(exist_ok=True)
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = build(tape, src)
        for n in actions or (
            "evidence",
            *SAMPLES,
            *[k + "_queue" for k in SAMPLES],
            "stock",
        ):
            if n == "evidence":
                d = out / n
                evidence(tape, db, d, modes=MODES)
                export(d / "plans.csv", list(db.table.values()))
                (d / "specs.json").write_bytes((src / "specs.json").read_bytes())
            elif n in SAMPLES:
                run_one(
                    n, tape, db, out, rules=RULES, selector=select, reference=baseline
                )
            elif n == "stock":
                for sample in STOCK:
                    stock(
                        tape,
                        db,
                        src,
                        out,
                        rules=RULES,
                        selector=select,
                        modes=MODES,
                        sample=sample,
                    )
            elif n.endswith("_queue") and n[:-6] in SAMPLES:
                compare(n[:-6], tape, db, out / n, rules=QUEUE, selector=select)
            else:
                raise ValueError("unknown step")


if __name__ == "__main__":
    src, output, *actions = sys.argv[1:]
    run(Path(src), Path(output), actions)
