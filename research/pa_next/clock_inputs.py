"""Rebuild lagged rankings, geometry, training mask and bar resolution independently."""

import sys
from math import fsum
from pathlib import Path
from statistics import median

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from clock_panel import CLOCKS, manifest, windows
from compare import export, loadcsv
from cushion_panel import at
from opening_paths import read
from opening_range import START, calendar
from opening_review import verify_signal
from recent_inputs import SHIFT
from room_features import FEATURES
from room_forecast import cutoff
from room_review import keyed, verify_fit, verify_geometry
from route_review import reconstruct
from verify_minute import require, same


def ranking(root, folder, times, bars):
    ranks = loadcsv(folder / "rank.csv")
    expected = {
        (int(r["session"]), r["symbol"]): r for r in loadcsv(folder / "signals.csv")
    }
    require(len(expected) == len(loadcsv(folder / "signals.csv")))
    seen = set()
    ny = list(calendar())
    i = 0
    for hour, days in times.items():
        totals = {}
        for s, a in bars.items():
            values = totals[s] = []
            for t, end in days:
                z = at(a, t, end)
                if len(z) == 26 and max(z[:, 2]) > min(z[:, 3]) and fsum(z[:, 5]) > 0:
                    values.append(
                        (fsum(z[:, 5]), (max(z[:, 2]) - min(z[:, 3])) / z[0, 1])
                    )
                else:
                    values.append(None)
        for j, (t, end) in enumerate(days):
            require(
                end - t == 23400
                and t % 86400 == hour * 3600
                and (not j or t - days[j - 1][0] == 86400)
            )
            require(all(t >= b or end <= a for a, b in ny))
            if t < START:
                continue
            scores = []
            for s, values in totals.items():
                v = values[j - 10 : j]
                if len(v) == 10 and None not in v:
                    scores.append((-fsum(r[0] for r in v), s, median(r[1] for r in v)))
            for place, (neg, s, typical) in enumerate(sorted(scores)[:24], 1):
                row = ranks[i]
                i += 1
                require(
                    row["symbol"] == s
                    and int(row["session"]) == t
                    and int(row["hour"]) == hour
                )
                same(row["prior"], -neg)
                same(row["normal"], typical)
                same(row["rank"], place)
                require((row["status"] == "eligible") == ((t, s) in expected))
                if (t, s) in expected:
                    r = expected[t, s]
                    same(r["normal"], typical)
                    same(r["rank"], place)
                    seen.add((t, s))
    require(seen == expected.keys() and i == len(ranks))
    return i


def target(e, y, m, f):
    start, end = e["entry_time"], e["exit_end"]
    same(start, y["entry"])
    same(end, y["settled"])
    z = at(m, start, end)
    require(len(z) * 60 == end - start and z[0, 5] > 0 and z[-1, 5] > 0)
    d = e["side"]
    funding = dict(at(f, start + 1, end))
    capital = -e["entry"] * 0.0014
    sold = e["first"] or e["trim"]
    price = e["half"] if e["first"] else e["trim_px"]
    left = 1.0
    best = -float("inf")
    for t, o, h, l, c, q in z:
        capital -= d * o * left * funding.get(t, 0.0)
        if t == sold:
            capital += 0.5 * (d * (price - e["entry"]) - 0.0014 * price)
            left = 0.5
        if q > 0:
            x = h if d > 0 else l
            best = max(best, capital + left * (d * (x - e["entry"]) - 0.0014 * x))
    x = e["final_px"]
    net = capital + left * (d * (x - e["entry"]) - 0.0014 * x)
    same(y["net_r"], net / e["unit"])
    same(y["best_r"], best / e["unit"])
    require(int(y["dead"]) == int(best / e["unit"] <= 1e-8))


def check(root, folder, dest, expected=None):
    manifest()
    dest.mkdir()
    with np.load(root / "sessions.npz") as z:
        bars = dict(z)
    days = {h: list(windows(h)) for h in CLOCKS}
    index = {h: {a: i for i, (a, b) in enumerate(v)} for h, v in days.items()}
    count = ranking(root, folder, days, bars)
    print("ranks", count, flush=True)
    db = read(folder)
    xs = keyed(loadcsv(folder / "evidence.csv"))
    local = keyed(loadcsv(folder / "local.csv"))
    ys = keyed(loadcsv(folder / "resolved.csv"))
    flags = keyed(loadcsv(folder / "structure.csv"))
    require(
        db.plans.keys() == xs.keys() == local.keys() == flags.keys()
        and ys.keys() == db.events["runner"].keys()
    )
    checked = []
    with StudyTape(root) as tape:
        for r in loadcsv(folder / "signals.csv"):
            s = r["symbol"]
            start = int(r["session"])
            k = r["key"]
            end = int(r["end"])
            a = bars[s]
            tick = float(tape.meta[s]["tickSz"])
            verify_signal(r, a, tick, start + 23400)
            m, f = tape.prices("range", s)
            u = at(m, end - 2700, end)
            require(np.array_equal(u[:, 0], np.arange(end - 2700, end, 60)))
            volume = u[-15:, 5]
            passes = volume[-1] > 0 and sorted(volume)[1] * 0.1 >= 90
            require((k in db.plans) == passes)
            if not passes:
                continue
            p = db.plans[k]
            h = (start % 86400) // 3600
            verify_geometry(xs[k], p, r, days[h], index[h], a, tape)
            require(
                all(local[k][j] == xs[k][j] for j in ("n", "rank", "stamp", *FEATURES))
            )
            require(
                int(xs[k]["history_end"]) < start
                and int(xs[k]["cutoff"])
                == int(local[k]["cutoff"])
                == cutoff(end)
                <= min(end, SHIFT)
            )
            sign = reconstruct(p, at(a, end - 3600, end - 900), u, float(r["edge"]))
            for name, v in zip(
                ("impulse", "pressure", "active", "structure", "turns"),
                sign,
                strict=True,
            ):
                require(flags[k][name] == str(v))
            require(flags[k]["positive"] == xs[k]["positive"])
            if k in ys:
                target(db.events["runner"][k], ys[k], m, f)
            checked.append(
                {
                    "key": k,
                    "end": end,
                    "clock": h,
                    "rank": r["rank"],
                    "cutoff": xs[k]["cutoff"],
                    "last": xs[k]["history_end"],
                    "fixed": xs[k]["positive"],
                    "local": local[k]["positive"],
                    "resolved": int(k in ys),
                }
            )
    for model, values, snapshots, train, results in (
        (
            "fixed",
            xs,
            "snapshots",
            keyed(loadcsv(root / "fit" / "evidence.csv")),
            keyed(loadcsv(root / "fit" / "resolved.csv")),
        ),
        ("adapted", local, "adapted", xs, ys),
    ):
        fit = verify_fit(values, loadcsv(folder / (snapshots + ".csv")), train, results)
        require(all(int(x["last"]) < int(x["cutoff"]) <= SHIFT for x in fit))
        export(dest / (model + ".csv"), fit)
    export(dest / "coverage.csv", checked)
    print(len(checked), len(ys), flush=True)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
