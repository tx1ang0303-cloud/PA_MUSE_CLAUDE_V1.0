"""Offline second implementation of split grades, touch races and score admission checks."""

import argparse
import json
import math
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from compare import export, loadcsv
from stage_verify import check_grades
from verify_minute import audit, require, same


def check_e(training, src, plans, *, cohort="E"):
    require(cohort in ("E", "F"))
    table = loadcsv(src / (cohort.lower() + "_scored.csv"))
    require(all(int(r["reserved"]) and r["year"] == "2026" for r in table))
    require(
        {r["key"] for r in table if int(r["rating"])}
        == {k for k, r in plans.items() if r["cohort"] == cohort}
    )
    with TemporaryDirectory(dir=src.parent) as tmp:
        dest = Path(tmp)
        export(dest / "holdout.csv", table)
        export(
            dest / "decisions.csv",
            [
                dict(
                    key=r["key"],
                    market=r["market"],
                    asof=r["asof"],
                    signal=r["end"],
                    swing_avg=r["estimate"],
                    swing_se=r["error"],
                    swing_score=r["rating"],
                )
                for r in table
            ],
        )
        meta = check_grades(SimpleNamespace(dest=training, confirm=dest))
    return dict(
        meta,
        stock=sum(r["market"] == "stock" for r in table),
        stock_pass=sum(r["market"] == "stock" and int(r["rating"]) > 0 for r in table),
    )


def check_grade(p, r):
    d = int(p["side"])
    x, s, a, b = [Fraction(p[v]) for v in ["entry", "stop", "partial", "target"]]
    adverse = s - d * x / 1000
    cost = Fraction(14, 10000)
    loss = d * (x - adverse) + (x + adverse) * cost
    fill = x + d * x / 2000
    first, last = [((px - fill) * d - cost * (fill + px)) / loss for px in (a, b)]
    same(first, r["first_r"])
    same(last, r["last_r"])
    value = int(50 * (min(2, first) + min(2, last))) if first > 0 else 0
    require(
        value == int(r["halves"])
        and (value if first >= Fraction(1, 2) else 0) == int(r["floor"])
    )
    gap = d * (x - s)
    room = (d * (b - x) - cost * (x + b)) / (gap + cost * (x + s))
    require(int(r["room"]) == int(100 * min(2, room) * gap / (gap + cost * (x + s))))


def verify(src, out, training, history, recent):
    specs = json.loads((src / "specs.json").read_text())
    plans = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    scores = {r["key"]: r for r in loadcsv(out / "scores.csv")}
    require(len(plans) == 1169 and plans.keys() == scores.keys())
    for k, r in plans.items():
        check_grade(r, scores[k])
    report = dict(candidates=len(plans), new_models=check_e(training, src, plans))
    old = {
        "2025": "2025_full_neutral",
        "2026": "2026_full_neutral",
        "D25": "2025_isolated_neutral",
        "D26": "2026_isolated_neutral",
        "recent": "recent_neutral",
    }
    for label, prefix in old.items():
        for suffix in [".csv", "_decisions.csv"]:
            f = (recent if label == "recent" else history) / (prefix + suffix)
            require(f.read_bytes() == (out / (label + "_room" + suffix)).read_bytes())
    report["exact_prior_ledgers"] = len(old) * 2
    z = json.loads((out / "results.json").read_text())
    require(
        set(z)
        == {
            a + "_" + b
            for a in [*old, "E26", "expanded"]
            for b in ["room", "halves", "floor"]
        }
    )
    n = 0
    checks = 0
    cases = 0
    failures = {}
    with np.load(src / "minutes.npz") as tape:

        @lru_cache(maxsize=4096)
        def bars(k):
            p = plans[k]
            data = tape[p["period"] + "_" + p["symbol"]]
            i = int(np.searchsorted(data[:, 0], int(p["end"])))
            return data[i - 15 : i + 15].copy()

        @lru_cache(maxsize=8192)
        def touch(k, t):
            r = plans[k]
            start = int(r["end"])
            require(start <= t < int(r["expiry"]) and (t - start) % 60 == 0)
            a = bars(k)
            clock = start - 900
            for row in a:
                if row[0] >= t:
                    break
                require(row[0] == clock)
                clock += 60
                if row[0] < start or row[5] <= 0:
                    continue
                if (
                    row[2] >= float(r["entry"])
                    if r["side"] == "1"
                    else row[3] <= float(r["entry"])
                ):
                    return True
            require(clock == t)
            return False

        for name, v in z.items():
            mode = name.split("_")[-1]
            arr = loadcsv(out / (name + "_arrivals.csv"))
            receipts = loadcsv(out / (name + "_receipts.csv"))
            tally = Counter()
            serial = {}
            for r in receipts:
                seed = int(r["seed"])
                a, b = r["old"], r["new"]
                p = plans[a]
                t, u = int(r["start"]), int(r["ack"])
                epoch = int(p["end"])
                require(
                    u == t + 60
                    and plans[b]["end"] == p["end"]
                    and t == serial.get((seed, epoch), epoch)
                )
                require(int(scores[b][mode]) > int(scores[a][mode]) > 0)
                require(not touch(a, t) and not touch(b, t))
                state = r["outcome"]
                require(state in ("confirmed", "missed", "uncertain"))
                require((state == "uncertain") == touch(a, u))
                if state == "confirmed":
                    require(not touch(b, u))
                    # Independently calculate the renewed turnover cap at the acknowledgement.
                    w = [q[5] for q in bars(b) if u - 900 <= q[0] < u]
                    require(len(w) == 15 and w[-1] > 0 and sum(q > 0 for q in w) >= 12)
                    require(
                        0
                        < float(r["margin"])
                        <= min(float(plans[b]["volume_cap"]), median(w) / 10) + 1e-9
                    )
                for k in ("risk", "margin"):
                    require(0 < float(r["request_" + k]) <= float(r["old_" + k]))
                    require(0 <= float(r[k]) <= float(r["request_" + k]))
                    require((float(r[k]) > 0) == (state == "confirmed"))
                tally[seed, state] += 1
                serial[seed, epoch] = u if state != "uncertain" else -1
            require(len(arr) == 64 and len(receipts) == v["arrivals"]["requests"])
            n += len(receipts)
            for i, r in enumerate(arr):
                require(int(r["seed"]) == i)
                for k in ["confirmed", "uncertain", "missed"]:
                    require(tally[i, k] == int(r[k]))
                for k in ["net", "stress"]:
                    same(
                        float(r["delayed_" + k]) - float(r["fifo_" + k]),
                        r["delayed_delta_" + k],
                    )
                    same(
                        float(r["bounded_" + k]) - float(r["fifo_" + k]),
                        r["delta_" + k],
                    )
            same(
                median(float(r["delayed_delta_net"]) for r in arr),
                v["arrivals"]["delay_net"],
            )
            cases += len(arr)
            for suffix in ("", "_fifo", "_bounded", "_delay"):
                label = name + suffix
                positions = loadcsv(out / (label + ".csv"))
                intent = loadcsv(out / (label + "_decisions.csv"))
                for q in intent:
                    require(int(q["score"]) == int(scores[q["key"]][mode]) > 0)
                    if suffix == "_delay":
                        require(not touch(q["key"], int(q["submitted_at"])))
                for row in positions:
                    require(
                        int(row["side"])
                        * (float(row["stop"]) - float(row["initial_stop"]))
                        >= 0
                    )
                    if suffix == "_delay":
                        require(int(row["entry_time"]) >= int(row["submitted_at"]))
                total = math.fsum(float(q["net"]) for q in positions)
                stress = math.fsum(float(q["stress"]) for q in positions)
                if not suffix:
                    require(audit(out, label, v, specs) == v["audit"])
                    same(total, v["sections"]["total"]["net"])
                    same(stress, v["sections"]["total"]["stress"])
                else:
                    prefix = "delayed" if suffix == "_delay" else suffix[1:]
                    same(total, arr[0][prefix + "_net"])
                    same(stress, arr[0][prefix + "_stress"])
                checks += 1
            failures[name] = v["failed"]
    report.update(ledgers=checks, paired_seeds=cases, receipts=n, failed=failures)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for field in ["inputs", "results", "training", "history", "recent", "output"]:
        cli.add_argument(field, type=Path)
    a = cli.parse_args()
    result = verify(a.inputs, a.results, a.training, a.history, a.recent)
    with a.output.open("x") as f:
        json.dump(result, f, indent=1)
    print({k: v for k, v in result.items() if k != "failed"})
