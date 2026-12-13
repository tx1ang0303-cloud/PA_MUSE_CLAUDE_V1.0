"""PA41. Cohort membership is locked at the close of the parent bar."""

import sys
from collections import Counter
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from analog_queue import compare
from analog_study import run_one, stock
from attempt_study import periods, prepare
from balance_study import StudyTape
from compare import export, loadcsv
from legs_inputs import rates
from level_setup import clearance, retest
from path_study import evidence
from payoff_study import ranking
from regime_study import replay
from session_study import STOCK, build
from verify_minute import require
from wave_inputs import months

MODES = ("plain", "bounce", "pair", "hour")
RULES = {
    "plain": ("double", "plain"),
    "bounce": ("double", "bounce"),
    "clear": ("clear", "bounce"),
    "pullback": ("pullback", "bounce"),
    "retest": ("retest", "bounce"),
    "touch": ("touch", "bounce"),
    "cut": ("retest", "plain"),
    "pair": ("retest", "pair"),
    "combined": ("combined", "bounce"),
    "hour": ("retest", "hour"),
}
QUEUE = ("bounce", "retest", "combined", "hour")


def control(label):
    return {
        "cut": "retest",
        "pair": "retest",
        "hour": "retest",
        "touch": "pullback",
    }.get(label, "bounce")


def samples(src):
    if (src / "band.json").exists():
        return ("late",)
    return (
        ("upper", "lower", "late") if (src / "ranking.csv").exists() else periods(src)
    )


def books(names):
    return {
        n: "stock" if n == "late" else "stock_" + n
        for n in names
        if n in (*STOCK, "upper", "lower", "all")
    }


def membership(src):
    if not (src / "ranking.csv").is_file():
        return {}
    calendar = months()
    rank = {
        (int(r["start"]), r["symbol"]): int(r["rank"])
        for r in loadcsv(src / "ranking.csv")
        if int(r["rank"]) <= 60
    }
    return {
        r["key"]: rank[max(t for t in calendar if t <= int(r["end"])), r["symbol"]]
        for r in loadcsv(src / "signals.csv")
    }


def create(tape, src):
    prior = prepare(tape, src, modes=("plain",))
    band = membership(src)
    logs = prior.log
    rows = []
    stats = []
    lookup = {}
    with np.load(src / "frames.npz") as f:
        frames = dict(f)
    for r, j in zip(loadcsv(src / "signals.csv"), logs, strict=True):
        lookup[r["key"]] = r
        if j["reason"] != "seen":
            continue
        p = ranking(r, "floor")
        m, s = r["period"], p.symbol
        a, _ = tape.prices(m, s)
        b = frames[m + "_" + s]
        close = b[b[:, 0].searchsorted(p.end), 4]
        i = a[:, 0].searchsorted(p.end)
        v = retest(
            p,
            float(r["edge"]),
            close,
            a[i : i + 105],
            float(tape.meta[s]["tickSz"]),
            owner="system",
        )
        if v:
            stats.append(dict(**v, period=m, origin=r["family"]))
    taken = set()

    def append(v, family):
        parent = lookup[v["parent"]]
        row = {
            field: v[field]
            for field in (
                "key",
                "symbol",
                "market",
                "setup",
                "side",
                "end",
                "expiry",
                "entry",
                "stop",
                "target",
                "exit_by",
                "decision_time",
                "wave_start",
                "extreme_end",
                "known_at",
                "partial",
                "gate",
                "edge",
                "parent",
                "parent_time",
                "bar",
                "wide",
                "score",
                "reserved",
                "coverage",
                "period",
                "origin",
            )
        }
        row["family"] = family
        row["direct"] = v.get("direct", 0)
        row["rank"] = band.get(row["parent"], 0)
        row = {k: "" if val is None else str(val) for k, val in row.items()}
        p = ranking(row, "floor")
        row.update({k: str(z) for k, z in clearance(p, parent).items()})
        rows.append(row)

    for v in prior.table.values():
        if "double" in v["family"].split("+") and int(v["wide"]):
            append(v, "double")
            taken.add((v["symbol"], int(v["end"])))
    counts = Counter((r["symbol"], r["end"]) for r in stats if r["score"] and r["wide"])
    for v in stats:
        key = v["symbol"], v["end"]
        v["unique"] = int(counts[key] == 1 and key not in taken)
        if v["unique"] and v["wide"] and v["score"]:
            append(v, "retest")
    rows.sort(key=lambda r: (int(r["end"]), r["symbol"]))
    db = build(tape, src, rows=rows, modes=MODES[:-1])
    db.events["hour"] = {}
    db.states["hour"] = db.pending
    for k, p in db.plans.items():
        db.arm[k, "hour"] = p.end
        hit = db.pending[k].hit
        # A trigger through the entry collar is a rejected order, not a fill.
        if k not in db.events["bounce"]:
            continue
        require(hit and hit == db.events["bounce"][k]["entry_time"])
        v = db.table[k]
        if v["family"] != "retest" or not int(v["clear"]):
            db.events["hour"][k] = dict(db.events["bounce"][k])
            continue
        prices, funding = tape.prices(db.series[k], p.symbol)
        timed = replace(p, exit_by=min(hit + 3600, p.exit_by or hit + 3600))
        event = replay(
            timed,
            v,
            tape.meta,
            set(),
            prices,
            rates(funding, p.end),
            rule="reserve",
            overlay="staged",
            not_before=p.end,
            wait_minutes=15,
            take_bounce=True,
        )
        require(
            event
            and event["entry_time"] == hit
            and not event["missing"]
            and event["exit_end"] <= db.events["bounce"][k]["exit_end"]
        )
        db.events["hour"][k] = event
    db.history = stats
    db.log = logs
    db.base = prior
    if band:
        span = months()[1], db.bounds["late"][1]
        db.bounds = {n: span for n in samples(src)}
        db.starts = lambda n: months()[1:-1]
    return db


def in_scope(db, k, n):
    rank = int(db.table[k]["rank"])
    if n == "upper":
        return 0 < rank <= 20
    if n == "lower":
        return 20 < rank <= 40
    if n == "all":
        return rank <= getattr(db, "rank_cap", 40)
    return db.series[k] == n


def select(db, n, label):
    group, m = RULES[label]

    def keep(k):
        if not in_scope(db, k, n):
            return False
        v = db.table[k]
        if group == "combined":
            return bool(int(v["clear"]))
        if v["family"] == "double":
            return group == "double" or (group == "clear" and int(v["clear"]))
        return (
            group == "pullback"
            or (group == "touch" and int(v["direct"]))
            or (group == "retest" and int(v["clear"]))
        )

    seq = sorted(
        (p for k, p in db.plans.items() if keep(k)), key=lambda p: (p.end, p.symbol)
    )
    if group == "combined":
        first = {}
        for p in seq:
            first.setdefault(db.table[p.key]["parent"], p)
        seq = list(first.values())
    require(len(seq) == len({(p.symbol, p.end) for p in seq}))
    return SimpleNamespace(
        seq=seq,
        modes={p.key: m for p in seq},
        pending=db.pending,
        rank=None,
        entries={p.key: db.events[m][p.key] for p in seq if p.key in db.events[m]},
    )


def simulate(tape, db, d, n):
    run_one(n, tape, db, d, rules=RULES, selector=select, reference=control)
    compare(n, tape, db, d / (n + "_queue"), rules=QUEUE, selector=select)


def orderbook(tape, db, d, n):
    stock(
        tape, db, d / "evidence", d, rules=RULES, selector=select, modes=MODES, sample=n
    )


def run(src, d, tasks):
    d.mkdir(exist_ok=True)
    names = samples(src)
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = create(tape, src)
        for task in tasks or ("evidence", *names):
            if task == "evidence":
                dest = d / task
                evidence(tape, db, dest, modes=MODES)
                for k, v in [
                    ("plans", list(db.table.values())),
                    ("parents", db.log),
                    ("patterns", db.history),
                ]:
                    export(dest / (k + ".csv"), v)
                (dest / "specs.json").write_bytes((src / "specs.json").read_bytes())
                print(
                    len(db.log),
                    len(db.history),
                    len(db.plans),
                    Counter(
                        (r["family"], r["market"], r["clear"])
                        for r in db.table.values()
                    ),
                    flush=True,
                )
            elif task in names:
                simulate(tape, db, d, task)
            elif task == "stock":
                for n in books(names):
                    orderbook(tape, db, d, n)
            else:
                raise ValueError(task)


if __name__ == "__main__":
    a, b, *tasks = sys.argv[1:]
    run(Path(a), Path(b), tasks)
