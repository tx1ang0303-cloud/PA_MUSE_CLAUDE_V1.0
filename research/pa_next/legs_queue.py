"""Exploratory, not a pre-registered selection. Compare only paper confirmations."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from account import run
from allocation import split_rooms
from balance_queue import decompose
from balance_study import StudyTape
from compare import export, loadcsv
from legs_study import members, select
from liquid_study import Delay
from payoff_study import prepare
from queue_probe import arrivals
from retention_verify import check_arrivals
from verify_minute import audit, require


def check_amounts(rows, seq):
    rooms = {p.key: tuple(float(x) / 2 for x in split_rooms(p)) for p in seq}
    reduced = 0
    accepted = 0
    for r in rows:

        def improves(field):
            return all(
                float(r[field]) * b > float(r["old_risk"]) * a + 1e-8
                for a, b in zip(rooms[r["old"]], rooms[r["new"]], strict=True)
            )

        if not improves("request_risk"):
            reduced += 1
        if r["outcome"] == "confirmed" and not improves("risk"):
            accepted += 1
    return dict(request_fails=reduced, confirmed_fails=accepted)


def test(out, case, mode, rows, tape, ledger):
    pool = members(select(rows, case), mode)
    seq, caps, guards = prepare(pool, "floor")
    lookup = {r["key"]: r for r in pool}
    year = "2025" if case == "2025" else "2026"
    delay = Delay(seq, lambda s: tape.prices(year, s)[0])
    base = case + "_" + mode
    original = loadcsv(out / (base + "_arrivals.csv"))
    earlier = loadcsv(out / (base + "_receipts.csv"))
    name = base + "_dual"
    sims = []
    log = []
    for item in original:
        seed = int(item["seed"])
        delay.log.clear()
        actual, decisions, changes, c = run(
            arrivals(seq, seed),
            tape.meta,
            lambda p: ledger.get(p.key),
            "bounded",
            caps=caps,
            input_order=True,
            side_limits=guards,
            delay=delay,
            dual=True,
        )
        log.extend(dict(seed=seed, **r) for r in delay.log)
        require(c["peak_slots"] <= 5 and c["swaps"] == c.get("confirmed", 0))
        record = dict(seed=seed, peak_slots=c["peak_slots"], fills=c["fills"])
        for k in ("requests", "uncertain", "missed", "confirmed"):
            record[k] = c.get(k, 0)
        for metric in ["net", "stress"]:
            x = math.fsum(t[metric] for t in actual)
            record["fifo_" + metric] = float(item["fifo_" + metric])
            record["delayed_" + metric] = x
            record["delayed_delta_" + metric] = x - record["fifo_" + metric]
            record["versus_score_" + metric] = x - float(item["delayed_" + metric])
        sims.append(record)
        if seed == 0:
            for suffix, data in [
                ("", actual),
                ("_decisions", decisions),
                ("_changes", changes),
            ]:
                export(out / (name + suffix + ".csv"), data)
            audit(
                out,
                name,
                dict(account=c, sections=dict(total=dict(net=record["delayed_net"]))),
                tape.meta,
            )
    export(out / (name + "_arrivals.csv"), sims)
    export(out / (name + "_receipts.csv"), log)
    info = dict(
        arrivals={
            k: sum(x[k] for x in sims)
            for k in ("requests", "uncertain", "confirmed", "missed")
        }
    )
    stats = info["arrivals"]
    for metric in ["net", "stress"]:
        for key, label in [("delayed_delta_", "delay_"), ("versus_score_", "score_")]:
            values = [x[key + metric] for x in sims]
            stats[label + metric] = median(values)
            stats[label + metric + "_wins"] = sum(x > 1e-9 for x in values)
            stats[label + metric + "_losses"] = sum(x < -1e-9 for x in values)
        stats["absolute_" + metric] = median(x["delayed_" + metric] for x in sims)
    info["attribution"] = decompose(out, name, seq, ledger)
    info["original"] = check_amounts(earlier, seq)
    info["dual"] = check_amounts(log, seq)
    require(not any(info["dual"].values()))
    check_arrivals(out, name, info, lookup, tape, set(caps))
    return info


def study(src, out):
    rows = loadcsv(src / "plans.csv")
    ledger = json.loads((out / "events.json").read_text())["reserve"]
    with StudyTape(src) as tape:
        stats = {
            case: test(out, case, "abc", rows, tape, ledger) for case in ["2025", "all"]
        }
    with (out / "dual.json").open("x") as f:
        json.dump(stats, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("src", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    study(a.src, a.out)
