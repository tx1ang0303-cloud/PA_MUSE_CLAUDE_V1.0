"""Population replay. Observed turnover after entry is a diagnostic only."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from account import run
from balance_gate import METHODS
from balance_queue import decompose
from balance_study import CASES, StudyTape, member
from compare import export, loadcsv
from depth_sample import legs
from floor_probe import readplan
from paper_delay import PaperDelay
from payoff_study import groups, permutations, prepare, window
from regime_study import replay
from retention_verify import check_arrivals
from stage_verify import equity
from swing_study import cash_cap, weekly
from verify_minute import audit, require, same


def policies(method):
    return (
        ("prior", "tail", "pullback", "both")
        if method in ("base", "mirror", "shared")
        else ("prior", "tail")
    )


def limit(a, at):
    original = cash_cap(a, at)
    if not original:
        return 0.0
    i = int(a[:, 0].searchsorted(at))
    vol = a[i - 15 : i, 5]
    return min(original, float(np.partition(vol, 1)[1]) * 0.1)


class Delay(PaperDelay):
    def cap(self, p, at, ceiling):
        return min(super().cap(p, at, ceiling), limit(self.windows[p.key], at))


def build(src, out):
    rows = loadcsv(src / "plans.csv")
    known = {r["symbol"] for r in rows if r["cohort"] == "D"}
    by = {}
    caps = {}
    with StudyTape(src) as tape:
        for mode in ["prior", "pullback"]:
            data = {}
            for row in rows:
                p = readplan(row)
                a, f = tape.prices(row["period"], p.symbol)
                same(cash_cap(a, p.end), row["volume_cap"])
                caps[p.key] = limit(a, p.end)
                i, j = f[:, 0].searchsorted([p.end - 28800, p.end + 74 * 3600])
                event = replay(
                    p,
                    row,
                    tape.meta,
                    known,
                    a,
                    f[i:j],
                    rule="reserve",
                    retest=mode == "pullback",
                )
                if event:
                    require(event["missing"] == event["trim"] == 0)
                    data[p.key] = event
            by[mode] = data
    for name, data in [*by.items(), ("caps", caps)]:
        (out / (name + ".json")).write_text(json.dumps(data, allow_nan=False))


def measure(rows, prices, meta):
    details = []
    for r in rows:
        s = r["symbol"]
        a = prices(s)
        for kind, t, px, left in legs(r):
            bar = a[a[:, 0].searchsorted(t)]
            require(bar[0] == t and bar[5] > 0)
            q = r["qty"] * left
            share = q * float(meta[s]["ctVal"]) * px / float(bar[5])
            details.append(
                dict(
                    key=r["key"],
                    leg=kind,
                    time=t,
                    price=px,
                    qty=q,
                    turnover=bar[5],
                    share=share,
                )
            )
    return details


def job(args):
    src, prior, out, case, queue = args
    rows = [r for r in loadcsv(src / "plans.csv") if member(r, case)]
    plans = {r["key"]: r for r in rows}
    bank = {
        k: json.loads((out / (k + ".json")).read_text())
        for k in ("prior", "pullback", "caps")
    }
    year = "2025" if case in ("2025", "D25") else "2026"
    results = {}
    window_times = window(case)
    with StudyTape(src) as tape:
        meta = tape.meta

        def prices(s):
            return tape.prices(year, s)[0]

        for method in METHODS:
            candidates = [r for r in rows if int(r[method]) > 0]
            for policy in policies(method):
                label = "_".join((case, method, policy))
                lower = policy in ("tail", "both")
                trigger = policy in ("pullback", "both")
                allowed = (
                    [
                        dict(r, volume_cap=bank["caps"][r["key"]])
                        for r in candidates
                        if bank["caps"][r["key"]] > 0
                    ]
                    if lower
                    else candidates
                )
                seq, caps, guards = prepare(allowed, "halves")
                paths = bank["pullback" if trigger else "prior"]
                actual, d, swaps, c = run(
                    seq,
                    meta,
                    lambda p: paths.get(p.key),
                    "batch",
                    caps=caps,
                    side_limits=guards,
                )
                require(not swaps)
                for e in actual:
                    e["participation"] = (
                        e["qty"]
                        * float(meta[e["symbol"]]["ctVal"])
                        * e["entry"]
                        / e["turnover"]
                    )
                for suffix, data in [(".csv", actual), ("_decisions.csv", d)]:
                    export(out / (label + suffix), data)
                    if policy == "prior":
                        require(
                            (prior / (case + "_" + method + suffix)).read_bytes()
                            == (out / (label + suffix)).read_bytes()
                        )
                if policy == "prior":
                    counter = [
                        dict(signal=r["signal"], net=-r["net"], stress=-r["stress"])
                        for r in actual
                    ]
                stats = groups(case, actual)
                details = measure(actual, prices, meta)
                export(out / (label + "_legs.csv"), details)
                volume = {}
                for tag in ("entry", "first", "exit", "any"):
                    values = [
                        r["share"] for r in details if tag == "any" or r["leg"] == tag
                    ]
                    volume[tag] = dict(
                        n=len(values),
                        tenth=sum(n > 0.1 for n in values),
                        whole=sum(n > 1 for n in values),
                        peak=max(values, default=0.0),
                    )
                sample = dict(
                    account=c,
                    sections=stats,
                    volume=volume,
                    paired=weekly(actual + counter, window_times[0], window_times[-1]),
                )
                sample["audit"] = audit(out, label, sample, meta)
                sample["intraday"], days = equity(
                    int(year), actual, meta, lambda y, s: tape.prices(str(y), s), label
                )
                export(out / (label + "_daily.csv"), days)
                failures = [k for k, v in stats.items() if v["fail"]]
                if volume["any"]["tenth"]:
                    failures.append("participation")
                if stats["total"]["extra_cost"] <= 0:
                    failures.append("extra_cost")
                if policy != "prior":
                    baseline = results[case + "_" + method + "_prior"]
                    if any(
                        stats["total"][k] < baseline["sections"]["total"][k] - 1e-9
                        for k in ("net", "stress")
                    ):
                        failures.append("decline")
                    if sample["intraday"]["dd"] > baseline["intraday"]["dd"] + 1e-9:
                        failures.append("drawdown")
                if queue and method == "base" and lower:
                    delay = Delay(seq, prices)
                    comp = permutations(
                        out, label, seq, meta, paths, caps, guards, delay
                    )
                    parts = decompose(out, label, seq, paths)
                    sample["arrivals"] = comp
                    sample["attribution"] = parts
                    check_arrivals(out, label, sample, plans, tape, set(caps))
                    if (
                        min(
                            comp[k]
                            for k in (
                                "delay_stress",
                                "delay_net",
                                "median_stress",
                                "median_net",
                            )
                        )
                        <= 0
                        or parts["unique"] < 30
                        or min(parts["confirmed_net"], parts["confirmed_stress"]) <= 0
                    ):
                        failures.append("replacement")
                else:
                    failures.append("replacement_not_retested")
                sample["failures"] = failures + ["full_depth_unverified"]
                results[label] = sample
        print(
            case,
            [
                round(results[case + "_base_" + p]["sections"]["total"]["stress"], 2)
                for p in policies("base")
            ],
            flush=True,
        )
    return results


def study(src, prior, out, jobs, queue):
    out.mkdir()
    build(src, out)
    results = {}
    with ProcessPoolExecutor(jobs) as pool:
        for group in pool.map(job, [(src, prior, out, k, queue) for k in CASES]):
            results.update(group)
    (out / "results.json").write_text(json.dumps(results, allow_nan=False, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "prior", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    cli.add_argument("--skip-arrivals", action="store_true")
    a = cli.parse_args()
    study(a.src, a.prior, a.out, a.jobs, not a.skip_arrivals)
