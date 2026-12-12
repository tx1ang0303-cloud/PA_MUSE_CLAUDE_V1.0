"""Account experiments for the frozen balance protocol. Local portable inputs only."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from account import run
from balance_gate import METHODS, grade
from balance_queue import decompose
from compare import export, loadcsv
from floor_probe import readplan
from paper_delay import PaperDelay
from payoff_study import groups, permutations, prepare, window
from regime_study import replay
from retention import Tape
from stage_verify import equity
from swing_study import cash_cap, weekly
from verify_minute import audit, require, same

CASES = {
    "2025": ("prior", "D"),
    "2026": ("prior", "D"),
    "expanded": ("prior", "D", "E"),
    "combined": ("prior", "D", "E", "F"),
    "all": ("prior", "D", "E", "F", "G"),
    "D25": ("D",),
    "D26": ("D",),
    "E26": ("E",),
    "F26": ("F",),
    "G26": ("G",),
}
CONTROL = set(CASES) - {"G26", "all"}


class StudyTape(Tape):
    def __init__(self, src):
        from functools import lru_cache

        import numpy as np

        self.meta = json.loads((src / "specs.json").read_text())
        self.tapes = [np.load(src / "minutes.npz")]
        self.new = set()
        self.prices = lru_cache(maxsize=440)(self._fetch)


def camera(src, out):
    table = grade(src)
    export(out / "grades.csv", table)
    selected = {r["key"]: r for r in table if r["any"]}
    with StudyTape(src) as tape:
        rows = loadcsv(src / "universe.csv")
        hold = {r["symbol"] for r in rows if r["cohort"] == "D"}
        matched = {}
        for r in rows:
            if r["key"] not in selected:
                continue
            p = readplan(r)
            a, f = tape.prices(r["period"], p.symbol)
            same(cash_cap(a, p.end), r["volume_cap"])
            i, j = f[:, 0].searchsorted([p.end - 28800, p.end + 74 * 3600])
            event = replay(p, r, tape.meta, hold, a, f[i:j], rule="reserve")
            if not event:
                continue
            require(event["missing"] == 0 and event["trim"] == 0)
            matched[p.key] = event
        (out / "events.json").write_text(json.dumps(matched, allow_nan=False))
        print(
            "grades",
            len(table),
            "admitted union",
            len(selected),
            "fills",
            len(matched),
            flush=True,
        )


def focal(r):
    return r["market"] == "crypto" and r["family"] == "failure" and int(r["side"]) == -1


def funnel(rows, allowed, seq, d, t):
    by = {r["key"]: r for r in rows}
    out = {}
    for label, keys in (
        ("signals", by),
        ("admitted", [r["key"] for r in allowed]),
        ("ranked", [p.key for p in seq]),
        ("orders", [r["key"] for r in d]),
        ("fills", [r["key"] for r in t]),
    ):
        out[label] = [
            len(keys),
            sum(focal(by[k]) for k in keys),
            len({by[k]["symbol"] for k in keys}),
        ]
    for flag in [True, False]:
        trades = [r for r in t if focal(by[r["key"]]) == flag]
        out["focus" if flag else "other"] = {
            k: math.fsum(r[k] for r in trades) for k in ("net", "stress", "risk")
        }
    return out


def member(r, case):
    year = "2025" if case in ("2025", "D25") else "2026"
    return r["evaluate"] == "1" and r["period"] == year and r["cohort"] in CASES[case]


def job(spec):
    src, out, prior, case, queue = spec
    rows = [r for r in loadcsv(src / "universe.csv") if member(r, case)]
    year = 2025 if case in ("D25", "2025") else 2026
    grades = {r["key"]: r for r in loadcsv(out / "grades.csv")}
    events = json.loads((out / "events.json").read_text())
    result = {}
    w = window(case)
    with StudyTape(src) as tape:
        meta = tape.meta

        def prices(y, s):
            return tape.prices(str(y), s)

        for method in METHODS:
            name = case + "_" + method
            allowed = [r for r in rows if int(grades[r["key"]][method]) > 0]
            seq, caps, guards = prepare(allowed, "halves")
            t, d, swaps, c = run(
                seq,
                meta,
                lambda p: events.get(p.key),
                "batch",
                caps=caps,
                side_limits=guards,
            )
            require(not swaps)
            for e in t:
                e["participation"] = (
                    e["qty"]
                    * float(meta[e["symbol"]]["ctVal"])
                    * e["entry"]
                    / e["turnover"]
                )
            export(out / (name + ".csv"), t)
            export(out / (name + "_decisions.csv"), d)
            if method == "base":
                if case in CONTROL:
                    for ext in (".csv", "_decisions.csv"):
                        if (prior / (case + "_reserve" + ext)).read_bytes() != (
                            out / (name + ext)
                        ).read_bytes():
                            raise ValueError("baseline mismatch " + case + ext)
                counter = [
                    dict(signal=r["signal"], net=-r["net"], stress=-r["stress"])
                    for r in t
                ]
            stats = groups(case, t)
            info = dict(
                account=c,
                sections=stats,
                flow=funnel(rows, allowed, seq, d, t),
                paired=weekly(t + counter, w[0], w[-1]),
            )
            info["audit"] = audit(out, name, info, meta)
            info["intraday"], days = equity(year, t, meta, prices, name)
            export(out / (name + "_daily.csv"), days)
            failed = [k for k, s in stats.items() if s["fail"]]
            if method != "base":
                previous = result[case + "_base"]
                for k in ("net", "stress"):
                    if stats["total"][k] < previous["sections"]["total"][k] - 1e-9:
                        failed.append(k + "_decline")
                if info["intraday"]["dd"] > previous["intraday"]["dd"] + 1e-9:
                    failed.append("drawdown")
            if queue and method in ("base", "shared", "mirror"):
                delay = PaperDelay(seq, lambda s: prices(year, s)[0])
                a = permutations(out, name, seq, meta, events, caps, guards, delay)
                info["arrivals"] = a
                direct = decompose(out, name, seq, events)
                info["attribution"] = direct
                if (
                    direct["unique"] < 30
                    or min(direct["confirmed_net"], direct["confirmed_stress"]) <= 0
                ):
                    failed.append("direct_replacement_evidence")
                if (
                    min(
                        a[k]
                        for k in (
                            "median_net",
                            "median_stress",
                            "delay_net",
                            "delay_stress",
                        )
                    )
                    <= 0
                ):
                    failed.append("replacement")
            else:
                failed.append("replacement_not_retested")
            info["failed"] = failed + ["depth_unverified"]
            result[name] = info
        print(
            case,
            [round(q["sections"]["total"]["stress"], 2) for q in result.values()],
            flush=True,
        )
    return result


def study(src, prior, out, jobs, queue):
    out.mkdir()
    camera(src, out)
    result = {}
    with ProcessPoolExecutor(jobs) as pool:
        for group in pool.map(job, [(src, out, prior, k, queue) for k in CASES]):
            result.update(group)
    (out / "results.json").write_text(json.dumps(result, indent=1, allow_nan=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "prior", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--skip-arrivals", action="store_true")
    a = cli.parse_args()
    study(a.src, a.prior, a.out, a.jobs, not a.skip_arrivals)
