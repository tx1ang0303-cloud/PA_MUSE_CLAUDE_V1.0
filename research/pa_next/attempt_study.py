"""PA39 independent offline accounts. PA38 input folder plus separately collected depth."""

import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analog_queue import compare
from analog_study import run_one, stock
from attempt_setup import observe
from balance_study import StudyTape
from compare import export, loadcsv
from path_study import evidence
from payoff_study import ranking
from session_study import SAMPLES, STOCK, build
from verify_minute import require

MODES = ("plain", "early", "bounce", "bar", "pair")
QUEUE = ("single", "double", "hold")
RULES = {
    label + ("" if m == "plain" else "_" + m): (
        label,
        "plain" if m == "narrow" else m,
        m != "narrow",
    )
    for label in QUEUE
    for m in (*MODES, "narrow")
    if m not in ("bar", "pair") or label == "double"
}


def reference(label):
    return "single" if label in QUEUE else RULES[label][0]


def prepare(tape, src, *, modes=MODES):
    observed = []
    log = []
    with np.load(src / "frames.npz") as f:
        bars = dict(f)
    for row in loadcsv(src / "signals.csv"):
        p = ranking(row, "floor")
        n = row["period"]
        s = p.symbol
        stat = {
            "period": n,
            "market": p.market,
            "parent": p.key,
            "reason": "seen",
            "count": 0,
        }
        log.append(stat)
        if not int(row["coverage"]):
            stat["reason"] = "coverage"
            continue
        x = bars[n + "_" + s]
        prior = x[x[:, 0].searchsorted(p.end)]
        a, _ = tape.prices(n, s)
        j = a[:, 0].searchsorted(p.end)
        w = a[j - 15 : j]
        require(
            prior[0] == p.end
            and np.array_equal(w[:, 0], np.arange(p.end - 900, p.end, 60))
        )
        if prior[4] != w[-1, 4] or prior[2] < w[:, 2].max() or prior[3] > w[:, 3].min():
            stat["reason"] = "conflict"
            continue
        for r in observe(
            p, a[j : j + 105], float(tape.meta[s]["tickSz"]), owner="system"
        ):
            stat["count"] += 1
            observed.append(dict(**r, period=n, origin=row["family"]))
    observed.sort(key=lambda r: (r["end"], r["symbol"], r["key"], r["parent_time"]))
    count = Counter((r["symbol"], r["end"]) for r in observed if r["score"])
    rows = []
    for r in observed:
        r["unique"] = int(count[r["symbol"], r["end"]] == 1)
        if r["score"] and r["unique"]:
            rows.append({k: str(v) if v is not None else "" for k, v in r.items()})
    db = build(tape, src, rows=rows, modes=modes)
    db.history = observed
    db.log = log
    return db


def select(db, n, label):
    family, m, wide = RULES[label]
    seq = [
        p
        for k, p in db.plans.items()
        if db.series[k] == n
        and family in db.table[k]["family"].split("+")
        and (not wide or int(db.table[k]["wide"]))
    ]
    return SimpleNamespace(
        seq=seq,
        modes={p.key: m for p in seq},
        pending=db.pending,
        rank=None,
        entries={p.key: db.events[m][p.key] for p in seq if p.key in db.events[m]},
    )


def run(src, root, steps):
    root.mkdir(exist_ok=True)
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = prepare(tape, src)
        samples = periods(src)
        for n in steps or ("evidence", *samples, *[q + "_queue" for q in samples]):
            if n == "evidence":
                d = root / n
                evidence(tape, db, d, modes=MODES)
                for name, rows in [
                    ("plans", list(db.table.values())),
                    ("parents", db.log),
                    ("patterns", db.history),
                ]:
                    export(d / (name + ".csv"), rows)
                (d / "specs.json").write_bytes((src / "specs.json").read_bytes())
            elif n in samples:
                run_one(
                    n, tape, db, root, rules=RULES, selector=select, reference=reference
                )
            elif n.endswith("_queue") and n[:-6] in samples:
                compare(n[:-6], tape, db, root / n, rules=QUEUE, selector=select)
            elif n == "stock":
                for group in (s for s in samples if s in STOCK):
                    stock(
                        tape,
                        db,
                        root / "evidence",
                        root,
                        rules=RULES,
                        selector=select,
                        modes=MODES,
                        sample=group,
                    )
            else:
                raise ValueError(n)


def periods(src):
    available = {r["period"] for r in loadcsv(src / "signals.csv")}
    require(available <= set(SAMPLES))
    return tuple(n for n in SAMPLES if n in available)


if __name__ == "__main__":
    a, b, *steps = sys.argv[1:]
    run(Path(a), Path(b), steps)
