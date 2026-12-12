"""Pair quantity-matched protection experiments with full five-slot account replays."""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from account import amounts, run
from compare import export, loadcsv
from floor_probe import readplan
from paper_delay import PaperDelay
from payoff_study import SETS, choose_rows, groups, permutations, prepare, window
from regime_study import replay
from stage_verify import equity
from swing_study import cash_cap, weekly
from verify_minute import audit, require, same

METHODS = (
    "ladder",
    "minute_lock",
    "pivot",
    "green",
    "half",
    "size",
    "principal",
    "recover",
    "capacity",
    "reserve",
)
TOP = "pivot"


class Tape:
    def __init__(self, src, extra):
        self.rows = loadcsv(src / "plans.csv")
        self.meta = json.loads((src / "specs.json").read_text())
        self.tapes = [np.load(src / "minutes.npz")]
        self.new = set()
        if extra:
            group = json.loads((extra / "specs.json").read_text())
            self.new = set(group)
            require(not self.new.intersection(self.meta))
            self.meta.update(group)
            self.tapes.append(np.load(extra / "minutes.npz"))
            self.rows.extend(loadcsv(extra / "plans.csv"))
        self.rows.sort(key=lambda r: (int(r["end"]), r["symbol"]))
        require(len(set(r["key"] for r in self.rows)) == len(self.rows))
        self.prices = lru_cache(maxsize=96)(self._fetch)

    def _fetch(self, period, s):
        k = period + "_" + s
        z = self.tapes[int(s in self.new)]
        return z[k], z[k + "_rates"]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.prices.cache_clear()
        for z in self.tapes:
            z.close()

    def population(self, group):
        if group == "combined":
            return [r for r in self.rows if r["period"] == "2026"]
        if group == "F26":
            return [r for r in self.rows if r["cohort"] == "F"]
        return list(choose_rows([r for r in self.rows if r["cohort"] != "F"], group))


def viable(p, r, meta):
    lot = amounts(p, meta[p.symbol], 500.0, notional=float(r["volume_cap"]))
    return lot is not None and lot[1] >= 0.625


def calculate(task):
    src, extra, out, rule = task
    bank = {}
    with Tape(src, extra) as tape:
        hold = {r["symbol"] for r in tape.rows if r["cohort"] == "D"}
        for row in sorted(
            tape.rows, key=lambda r: (r["period"], r["symbol"], int(r["end"]))
        ):
            p = readplan(row)
            a, f = tape.prices(row["period"], p.symbol)
            same(cash_cap(a, p.end), row["volume_cap"])
            e = replay(p, row, tape.meta, hold, a, f, rule=rule)
            if not e:
                continue
            require(e["missing"] == 0 and e["trim"] == 0)
            bank[p.key] = e
    (out / (rule + "_paths.json")).write_text(json.dumps(bank, allow_nan=False))
    print(rule, len(bank), "filled paths", flush=True)


def matched(control, bank, keep, period):
    pairs = []
    for v in control:
        k = v["key"]
        z = bank[k]
        require(
            z["exit_end"] <= v["exit_end"]
            and z["entry_time"] == v["entry_time"]
            and z["entry"] == v["entry"]
        )
        active = k in keep
        net = z["net_r"] * v["risk"] if active else 0.0
        stress = z["stress_r"] * v["risk"] if active else 0.0
        pairs.append(
            dict(
                key=k,
                signal=v["signal"],
                symbol=v["symbol"],
                market=v["market"],
                risk=v["risk"],
                eligible=int(active),
                old_exit=v["exit_end"],
                new_exit=z["exit_end"] if active else 0,
                old_net=v["net"],
                new_net=net,
                old_stress=v["stress"],
                new_stress=stress,
                net=net - v["net"],
                stress=stress - v["stress"],
                old_peak=v["peak_r"],
                new_peak=z["peak_r"] if active else 0.0,
                old_red=v["red"],
                new_red=z["red"] if active else 0,
                old_first=v["first"],
                new_first=z["first"] if active else 0,
                protected=z.get("protected", 0) if active else 0,
                structures=z.get("structures", 0) if active else 0,
            )
        )
    red = [p for p in pairs if p["old_red"] and p["eligible"]]
    positive = [p for p in pairs if p["old_net"] > 0 and p["eligible"]]
    shortened = [p for p in positive if p["net"] < -1e-9]
    info = dict(
        base=len(pairs),
        filtered=sum(not p["eligible"] for p in pairs),
        red=len(red),
        rescued=sum(p["new_net"] >= 0 for p in red),
        avoided=math.fsum(p["net"] for p in red),
        cut=len(shortened),
        cost=-math.fsum(p["net"] for p in shortened),
        turned=sum(p["new_net"] < 0 for p in positive),
        early=sum(p["eligible"] and p["new_exit"] < p["old_exit"] for p in pairs),
        lost_first=sum(
            bool(p["old_first"]) and not p["new_first"] and p["eligible"] for p in pairs
        ),
        net=math.fsum(p["net"] for p in pairs),
        stress=math.fsum(p["stress"] for p in pairs),
        paired=weekly(pairs, period[0], period[-1]),
    )
    return pairs, info


def test_group(job):
    src, extra, prior, out, group, queue = job
    year = 2025 if group in ("2025", "D25") else 2026
    results = {}
    baseline = None
    with Tape(src, extra) as tape:
        rows = tape.population(group)
        period = rows[0]["period"]
        require(all(r["period"] == period for r in rows))
        prices = lambda y, s: tape.prices(period, s)
        for mode in METHODS:
            name = group + "_" + mode
            targets = (
                rows
                if mode not in ("size", "capacity")
                else [r for r in rows if viable(readplan(r), r, tape.meta)]
            )
            seq, caps, guards = prepare(targets, "halves")
            action = {"size": TOP, "capacity": "ladder"}.get(mode, mode)
            paths = json.loads((out / (action + "_paths.json")).read_text())
            actual, d, changes, counts = run(
                seq,
                tape.meta,
                lambda p: paths.get(p.key),
                "batch",
                caps=caps,
                side_limits=guards,
            )
            require(not changes)
            for e in actual:
                e["participation"] = (
                    e["qty"]
                    * float(tape.meta[e["symbol"]]["ctVal"])
                    * e["entry"]
                    / e["turnover"]
                )
            export(out / (name + ".csv"), actual)
            export(out / (name + "_decisions.csv"), d)
            if mode == "ladder":
                baseline = actual
                if group in SETS:
                    for ext in (".csv", "_decisions.csv"):
                        require(
                            (prior / (group + "_halves" + ext)).read_bytes()
                            == (out / (name + ext)).read_bytes()
                        )
            pairs, delta = matched(baseline, paths, caps, window(group))
            export(out / (name + "_matched.csv"), pairs)
            stats = groups(group, actual)
            info = dict(account=counts, sections=stats, matched=delta)
            info["audit"] = audit(out, name, info, tape.meta)
            info["intraday"], days = equity(year, actual, tape.meta, prices, name)
            export(
                out / (name + "_daily.csv"),
                [r for r in days if r["day"] >= window(group)[0]],
            )
            total = stats["total"]
            failed = [k for k, s in stats.items() if s["fail"]]
            if mode != "ladder":
                base = results[group + "_ladder"]
                for k in ("net", "stress"):
                    if total[k] < base["sections"]["total"][k] - 1e-9:
                        failed.append(k + "_decline")
                if info["intraday"]["dd"] > base["intraday"]["dd"] + 1e-9:
                    failed.append("drawdown")
            if queue and mode in (TOP, "recover", "reserve"):
                delay = PaperDelay(seq, lambda s: prices(year, s)[0])
                comparison = permutations(
                    out, name, seq, tape.meta, paths, caps, guards, delay
                )
                info["arrivals"] = comparison
                if min(comparison["median_net"], comparison["delay_net"]) <= 0:
                    failed.append("replacement")
            else:
                failed.append("replacement_not_retested")
            info["failed"] = failed + ["depth_unverified"]
            results[name] = info
            print(
                name,
                len(actual),
                round(total["net"], 3),
                round(total["stress"], 3),
                total["red"],
                total["breaches"],
                flush=True,
            )
    return results


def study(src, extra, prior, out, jobs, queue=True):
    out.mkdir()
    samples = (*SETS, "F26", "combined") if extra else SETS
    results = {}
    with ProcessPoolExecutor(jobs) as pool:
        list(
            pool.map(
                calculate,
                [
                    (src, extra, out, m)
                    for m in METHODS
                    if m not in ("size", "capacity")
                ],
            )
        )
        for section in pool.map(
            test_group, [(src, extra, prior, out, g, queue) for g in samples]
        ):
            results.update(section)
    (out / "results.json").write_text(json.dumps(results, indent=1, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "prior", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--extra", type=Path)
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument("--skip-arrivals", action="store_true")
    x = p.parse_args()
    study(x.source, x.extra, x.prior, x.out, x.jobs, not x.skip_arrivals)
