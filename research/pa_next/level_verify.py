"""Independent reconstruction from closed candles, timing, account and depth checks."""

import sys
from collections import Counter
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path

import numpy as np

from allocation import quality
from attempt_verify import candidates, check_file, clocks
from balance_study import StudyTape
from compare import export, loadcsv
from level_pool import audit
from level_study import MODES, RULES, create, samples, select
from liquid_study import limit
from payoff_study import ranking
from session_setup import signals
from verify_minute import require, same
from wave_inputs import months, observations


def check_universe(src, db):
    reserved = (src / "band.json").exists()
    lo, hi = (40, 60) if reserved else (0, 40)
    if reserved:
        require((src / "band.json").read_text() == "[40, 60]")
    calendar = months()
    rows = loadcsv(src / "ranking.csv")
    by_month = {}
    with np.load(src / "ranking_inputs.npz") as f, np.load(src / "frames.npz") as h:
        series = {}
        for k in f.files:
            series.setdefault(k[5:], []).append(f[k])
        streams = {}
        for s, v in series.items():
            a = np.concatenate(sorted(v, key=lambda z: z[0, 0]))
            require(np.all(np.diff(a[:, 0]) > 0))
            streams[s] = a
            for ix, t in enumerate(calendar[1:-1], 1):
                b = a[(a[:, 0] > calendar[ix - 1]) & (a[:, 0] <= t)]
                if (
                    len(b) < 100
                    or np.any(np.diff(b[:, 6]) != 1)
                    or np.any(b[:, 5] <= 0)
                ):
                    continue
                group = "stock" if b[-1, 7] > 0 else "crypto"
                by_month.setdefault((t, group), []).append(
                    (-float(np.sum(b[:, 5])), s, len(b), int(b[-1, 0]))
                )
        expected = {}
        keep = set()
        for (t, market), rows0 in by_month.items():
            for rank, (neg, s, count, last) in enumerate(sorted(rows0), 1):
                expected[t, s] = market, rank, -neg, count, last
                if lo < rank <= hi:
                    keep.add(s)
        require(
            len(rows) == len(expected) == len({(r["start"], r["symbol"]) for r in rows})
        )
        for r in rows:
            t, s = int(r["start"]), r["symbol"]
            require(
                expected[t, s]
                == (
                    r["market"],
                    int(r["rank"]),
                    float(r["amount"]),
                    int(r["bars"]),
                    int(r["last"]),
                )
            )
            require(
                calendar[calendar.index(t) + 1] == int(r["end"]) and int(r["last"]) <= t
            )
        require({"late_" + s for s in keep} == set(h.files))
        for s in keep:
            require(np.array_equal(streams[s], h["late_" + s]))
    for r in loadcsv(src / "signals.csv") + list(db.table.values()):
        at = int(r.get("parent_time", r["end"]))
        t = max(x for x in calendar if x <= at)
        rank = expected[t, r["symbol"]][1]
        require(lo < rank <= hi and ("rank" not in r or rank == int(r["rank"])))


def check_pullback(parent, tape, actual):
    s = parent["symbol"]
    t = int(parent["end"])
    a, _ = tape.prices(parent["period"], s)
    i = a[:, 0].searchsorted(t)
    d = int(parent["side"])
    level = D(parent["edge"])
    end_price = D(str(a[i - 1, 4]))
    first = None
    for j in range(1, 4 if parent["exit_by"] else 8):
        stamp = t + 900 * j
        if parent["exit_by"] and stamp + 1800 > int(parent["exit_by"]):
            break
        w = a[i + 15 * (j - 1) : i + 15 * j]
        if not len(w):
            break
        require(np.array_equal(w[:, 0], np.arange(stamp - 900, stamp, 60)))
        if np.any(w[:, 5] == 0):
            break
        hi, lo, op, cl = (
            D(str(x)) for x in (w[:, 2].max(), w[:, 3].min(), w[0, 1], w[-1, 4])
        )
        if hi >= max(D(parent["entry"]), D(parent["stop"])) or lo <= min(
            D(parent["entry"]), D(parent["stop"])
        ):
            break
        if first is None and (
            lo * 2 <= end_price + level if d > 0 else hi * 2 >= end_price + level
        ):
            first = j
        if first is None:
            continue
        ok = (
            (cl > op and cl > level and cl - lo >= hi - cl)
            if d > 0
            else (cl < op and cl < level and hi - cl >= cl - lo)
        )
        if not ok:
            continue
        require(actual is not None and int(actual["end"]) == stamp)
        tick = D(tape.meta[s]["tickSz"])
        q = a[i + (first - 1) * 15 : i + j * 15]
        worst = D(str(q[:, 3].min() if d > 0 else q[:, 2].max()))

        def away(px, sign, tick=tick):
            r = ROUND_CEILING if sign > 0 else ROUND_FLOOR
            return tick * ((px / tick).to_integral_value(rounding=r) + sign)

        entry = away(hi if d == 1 else lo, d)
        stop = away(worst, -d)
        require(
            abs(entry - stop) >= D(".0042") * (entry + stop)
            if actual["wide"]
            else abs(entry - stop) < D(".0042") * (entry + stop)
        )
        require(actual["direct"] == int((worst - level) * d <= 0))
        for name, val in [
            ("entry", entry),
            ("stop", stop),
            ("partial", parent["entry"]),
            ("target", parent["partial"]),
            ("edge", level),
            ("anchor", end_price),
            ("extreme_end", t + 900 * first),
            ("expiry", stamp + 900),
            ("side", d),
        ]:
            require(D(str(actual[name])) == D(str(val)))
        return
    require(actual is None)


def verify_setup(src, tape, db):
    prior = db.base
    parents = {p["key"]: p for p in loadcsv(src / "signals.csv")}
    observed = {r["parent"]: r for r in db.history}
    require(len(observed) == len(db.history))
    for j in db.log:
        if j["reason"] == "seen":
            check_pullback(parents[j["parent"]], tape, observed.pop(j["parent"], None))
    require(not observed)
    valid = {
        k for k, r in prior.table.items() if "double" in r["family"] and int(r["wide"])
    }
    taken = {(prior.plans[k].symbol, prior.plans[k].end) for k in valid}
    raw = [v for v in db.history if v["score"] and v["wide"]]
    by_pair = Counter((v["symbol"], v["end"]) for v in raw)
    for v in raw:
        p = ranking({k: str(x) if x is not None else "" for k, x in v.items()}, "floor")
        require(quality(p) == v["score"])
        key = p.symbol, p.end
        if key in taken or by_pair[key] != 1:
            continue
        a, _ = tape.prices(v["period"], p.symbol)
        i = a[:, 0].searchsorted(p.end)
        if limit(a[i - 15 : i], p.end) >= 90:
            valid.add(p.key)
    require(set(db.plans) == valid)
    for k, p in db.plans.items():
        v = db.table[k]
        parent = parents[v["parent"]]
        if v["family"] == "double":
            require(p == prior.plans[k])
        px, st, one = (D(str(x)) for x in (p.entry, p.stop, p.partial))
        s = p.side
        obstacles = [
            D(parent[name])
            for name in ("a_low", "a_high", "b_high", "b_low", "b_close", "edge")
        ] + [(D(parent["b_high"]) + D(parent["b_low"])) / 2, one]
        best = (
            min(x for x in obstacles if x >= px)
            if s > 0
            else max(x for x in obstacles if x <= px)
        )
        risk = (
            abs(px - st)
            + px * D("0.001")
            + D("0.0014") * (px + st - s * px * D("0.001"))
        )
        room = (
            abs(best - px)
            - px * D(".0005")
            - (px * (1 + s * D(".0005")) + best) * D(".0019")
        )
        require(
            D(v["level_px"]) == best
            and D(v["space"]) == room / risk
            and int(v["clear"]) == int(room >= risk)
        )
    for n in samples(src):
        sets = {m: {p.key for p in select(db, n, m).seq} for m in RULES}
        require(sets["plain"] == sets["bounce"] and sets["clear"] <= sets["bounce"])
        require(
            sets["touch"] <= sets["pullback"]
            and sets["retest"]
            == sets["cut"]
            == sets["pair"]
            == sets["hour"]
            <= sets["pullback"]
        )
        choices = {}
        for k in sets["retest"] | sets["clear"]:
            choices.setdefault(db.table[k]["parent"], []).append(k)
        require(
            sets["combined"]
            == {min(keys, key=lambda k: db.plans[k].end) for keys in choices.values()}
        )


def marks(tape, db, out):
    rows = []
    for k, e in db.events["bounce"].items():
        r = db.table[k]
        p = db.plans[k]
        a, _f = tape.prices(db.series[k], p.symbol)
        t = e["entry_time"]
        h = db.events["hour"][k]
        eligible = r["family"] == "retest" and int(r["clear"])
        if not eligible or e["exit_end"] <= t + 3600:
            require(h == e)
        else:
            j = int(a[:, 0].searchsorted(t + 3600))
            while j < len(a) and a[j, 5] == 0:
                j += 1
            require(j < len(a))
            if e["exit_end"] <= a[j, 0]:
                require(h == e)
            else:
                require(h["entry_time"] == t and e["entry"] == h["entry"])
                require(h["exit_end"] == a[j, 0] + 60 and h["final_px"] == a[j, 1])
                require(h["reason"] in ("time", "gap_stop", "crossed_guard"))
                for field in ("first", "trim"):
                    require(h[field] == (e[field] if e[field] < a[j, 0] else 0))
        i = int(a[:, 0].searchsorted(t))
        row = {
            q: r[q]
            for q in [
                "key",
                "period",
                "market",
                "symbol",
                "family",
                "origin",
                "rank",
                "level",
                "space",
                "clear",
                "direct",
            ]
        }
        row.update(
            entry=t,
            side=p.side,
            px=e["entry"],
            gross=e["gross_r"],
            fee=2 * e["cost_r"],
            funding=e["carry_r"],
            net=e["stress_r"],
            first=e["first"],
            reason=e["reason"],
            wait=e["wait_reason"],
        )
        same(row["gross"] - row["fee"] - row["funding"], row["net"])
        row.update(
            hour_net=h["stress_r"],
            hour_exit=h["exit_end"],
            hour_reason=h["reason"],
            exit=e["exit_end"],
            hour_px=h["final_px"],
            exit_px=e["final_px"],
        )
        for m in [15, 60]:
            px = gross = net = None
            w = a[i : i + m]
            stop = t + 60 * m
            valid = (
                (not p.exit_by or stop <= p.exit_by)
                and len(w) == m
                and np.array_equal(w[:, 0], np.arange(t, stop, 60))
                and min(w[:, 5]) > 0
            )
            if valid:
                px = float(w[-1, 4])
                gross = 10000 * p.side * (px / e["entry"] - 1)
                net = gross - 14 * (1 + px / e["entry"])
            row.update({f"close{m}": px, f"gross{m}": gross, f"after{m}": net})
        rows.append(row)
    export(out / "marks.csv", rows)


def verify(src, d, folder="audit"):
    check_file(
        "level_hour.json",
        "f2790adde7765af3adcd40bc36d5fa9458afa45980d6750bad848364e4a5fd71",
    )
    check_file(
        "level_protocol.json",
        "f4f8667b55f81ef91ae2653016363aa8eafbca42212a2cbc31107586c288540c",
    )
    names = samples(src)
    out = d / folder
    out.mkdir()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = create(tape, src)
        if (src / "ranking.csv").is_file():
            check_universe(src, db)
            opts = (
                {"cutoff": 60, "after": 40}
                if (src / "band.json").exists()
                else {"cutoff": 40}
            )
            candidates(
                src, db.base, tape, False, reconstruct=lambda x: observations(x, **opts)
            )
            check_keys = {r["key"] for r in loadcsv(src / "signals.csv")}
            require({r["parent"] for r in db.table.values()} <= check_keys)
        else:
            candidates(
                src,
                db.base,
                tape,
                names == ("past", "middle", "late"),
                reconstruct=signals,
            )
        verify_setup(src, tape, db)
        if (d / "evidence/depth.json").exists():
            import json

            folder = d / "evidence"
            require(
                [x["row"] for x in json.loads((folder / "depth.json").read_text())]
                == loadcsv(folder / "sample.csv")
            )
        clocks(db, tape, d, out, modes=MODES)
        marks(tape, db, out)
        audit(d, tape, db, out, names)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
