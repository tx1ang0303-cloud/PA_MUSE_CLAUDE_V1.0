"""PA69: separate directional evidence from quota, fill and protection decisions."""

import sys
from collections import defaultdict
from datetime import date
from hashlib import sha256
from math import fsum
from pathlib import Path
from statistics import median

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from chain_study import iso
from compare import export, loadcsv
from older_study import limits
from probe_signal import flag
from quote68_price import manifest as previous
from rotate_study import panel_data
from route_signal import pivots, routes
from verify_minute import require, same

PANELS = (("aligned", "ny"), ("original", "fresh"), ("original", "extra"))
HORIZONS = (60, 15)
CRITERIA = ("all", "pattern", "reject", "both", "wave", "joint", "plain")
DRAWS = 4000


def manifest():
    previous()
    require(
        sha256(
            Path(__file__)
            .with_name("edge69_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "1575c2b441556c9591f095dd831e5e8989f43ae60d8e635232295f6471f3215a"
    )


def week(t):
    return (date.fromisoformat(iso(t)).toordinal() - 1) // 7


def wave(x, side, t, edge):
    if (
        type(side) is not int
        or side not in (-1, 1)
        or x.shape != (45, 6)
        or not np.array_equal(x[:, 0], np.arange(t - 2700, t, 60))
        or not np.isfinite(x).all()
        or min(x[:, 5]) < 0
    ):
        raise ValueError("closed 45-minute sequence required")
    if min(x[:, 5]) == 0:
        return 0
    bars = x.reshape(9, 5, 6)
    highs = bars[:, :, 2].max(axis=1)
    lows = bars[:, :, 3].min(axis=1)
    top, bottom = (highs, lows) if side == 1 else (-lows, -highs)
    turns = pivots(top, bottom)
    if len(turns) != 3 or turns[0][0] != -1:
        return 0
    a, b, c = [y[2] for y in turns]
    return int(
        a <= c <= side * edge and side * x[-1, 4] > max(b, side * edge, side * x[-5, 1])
    )


def observation(x, f, t, d, horizon, deadline):
    if (
        type(d) is not int
        or d not in (-1, 1)
        or horizon not in HORIZONS
        or type(t) is not int
        or t % 900
    ):
        raise ValueError("bad horizon")
    a = t + 60
    b = a + horizon * 60
    if b > deadline:
        return None
    m = x[slice(*x[:, 0].searchsorted([a, b + 1]))]
    if (
        len(m) != horizon + 1
        or not np.array_equal(m[:, 0], np.arange(a, b + 1, 60))
        or min(m[0, 5], m[-1, 5]) <= 0
    ):
        return None
    i, j = f[:, 0].searchsorted([a, b], side="right")
    p, q = map(float, (m[0, 1], m[-1, 1]))
    require(p > 0 and q > 0 and np.isfinite(m).all() and np.all(m[:, 5] >= 0))
    cash = 0.0
    for u, r in f[i:j]:
        require((u - a) % 60 == 0 and np.isfinite(r))
        cash += d * r * m[int(u - a) // 60, 1]
    gross = d * (q - p) * 10000 / p
    funding = cash * 10000 / p
    raw = gross - funding
    turnover = 1 + q / p
    net = raw - 14 * turnover
    opposite = -raw - 14 * turnover
    # Independently book one unit in cash and use the minute index at each funding time.
    rates = {int(u): float(rate) for u, rate in f[i:j]}
    require(len(rates) == j - i)
    carry = fsum(float(row[1]) * rates.get(int(row[0]), 0.0) for row in m[1:])
    same(net, (d * (q - p - carry) - 0.0014 * (p + q)) * 10000 / p)
    same(opposite + net, -28 * turnover)
    return {
        "a": a,
        "b": b,
        "entry": p,
        "exit": q,
        "gross": gross,
        "funding": funding,
        "raw": raw,
        "turnover": turnover,
        "low": raw - 7 * turnover,
        "net": net,
        "hard": raw - 19 * turnover,
        "opposite": opposite,
    }


def scan(root, scores, group, panel):
    db, folder = panel_data(root, group, panel)
    marks = {r["key"]: r for r in loadcsv(root / "later" / panel / "structure.csv")}
    lo, *_, end = limits(group, "primary")
    recent = limits(group, "recent")[0]
    rows = []
    with StudyTape(folder) as tape:
        for r in loadcsv(scores / "calls.csv"):
            if r["group"] != group or r["panel"] != panel or int(r["stamp"]) < lo:
                continue
            k = r["key"]
            p = db.plans[k]
            z = marks[k]
            t = p.end
            require(
                t == int(z["stamp"]) == int(r["stamp"]) == p.known_at
                and t < end
                and p.side == int(z["side"])
                and p.symbol == r["symbol"] == z["symbol"]
                and r["family"] == z["family"]
                and 1 <= int(r["rank"]) <= 24
                and r["rank"] == z["rank"]
            )
            m, f = tape.prices("range", p.symbol)
            pre = m[slice(*m[:, 0].searchsorted([t - 2700, t]))]
            edge = float(db.table[k]["edge"])
            structure = wave(pre, p.side, t, edge)
            current = flag(pre[-15:], edge, p.side, t, owner="system")
            require(
                structure == int(z["structure"])
                and all(
                    current[n] == int(z[n])
                    for n in ("valid", "second", "both", "breakout")
                )
            )
            pattern = int(routes(z, raw=True)["turn_only"])
            require(pattern == int(r["pattern"]))
            arm = "main" if int(r["rank"]) <= 12 else "outer"
            tag = {
                "panel": panel,
                "key": k,
                "symbol": p.symbol,
                "stamp": t,
                "date": iso(t),
                "week": week(t),
                "recent": int(t >= recent),
                "market": p.market,
                "family": r["family"],
                "side": p.side,
                "arm": arm,
                "rank": int(r["rank"]),
                "pattern": pattern,
                "both": int(z["both"]),
                "wave": structure,
            }
            for h in HORIZONS:
                e = observation(m, f, t, p.side, h, min(end - 60, p.exit_by or end))
                fields = e or dict.fromkeys(
                    [
                        "a",
                        "b",
                        "entry",
                        "exit",
                        "gross",
                        "funding",
                        "raw",
                        "turnover",
                        "low",
                        "net",
                        "hard",
                        "opposite",
                    ]
                )
                rows.append(dict(**tag, horizon=h, valid=int(e is not None), **fields))
    require(len(rows) == len({(x["key"], x["horizon"]) for x in rows}))
    return rows


def groups(x):
    yield "all"
    yield "pattern" if x["pattern"] else "reject"
    if x["both"]:
        yield "both"
    if x["wave"]:
        yield "wave"
    if x["pattern"]:
        yield "joint" if x["wave"] else "plain"


def cluster(rows, rng):
    weekly = defaultdict(list)
    for x in rows:
        weekly[x["week"]].append(x["net"])
    n = len(weekly)
    if n < 2:
        return None, None
    sums = np.array([fsum(v) for _, v in sorted(weekly.items())])
    sizes = np.array([len(v) for _, v in sorted(weekly.items())])
    idx = rng.integers(n, size=(DRAWS, n))
    means = sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)
    q = np.quantile(means, [0.025, 0.975])
    return float(q[0]), float(q[1])


def excluded(rows, field):
    by = defaultdict(list)
    for r in rows:
        by[r[field]].append(r["net"])
    if len(by) < 2:
        return None
    winner = max(sorted(by), key=lambda k: fsum(by[k]))
    return fsum(x["net"] for x in rows if x[field] != winner) / (
        len(rows) - len(by[winner])
    )


def report(rows):
    buckets = defaultdict(list)
    for x in rows:
        if not x["valid"]:
            continue
        for pool in ("primary", "recent") if x["recent"] else ("primary",):
            for cut in groups(x):
                for split in ("all", x["family"], x["market"]):
                    buckets[
                        x["panel"], x["arm"], pool, x["horizon"], cut, split
                    ].append(x)
    out = []
    rng = np.random.default_rng(690614)
    for (panel, arm, pool, h, cut, split), v in sorted(buckets.items()):
        n = len(v)
        values = {
            k: fsum(x[k] for x in v) / n
            for k in (
                "gross",
                "funding",
                "raw",
                "turnover",
                "low",
                "net",
                "hard",
                "opposite",
            )
        }
        lower, upper = (
            cluster(v, rng) if split == "all" and arm == "main" else (None, None)
        )
        out.append(
            dict(
                panel=panel,
                arm=arm,
                pool=pool,
                horizon=h,
                cut=cut,
                segment=split,
                n=n,
                weeks=len({x["week"] for x in v}),
                profitable=sum(x["net"] > 0 for x in v),
                **values,
                median=median(x["net"] for x in v),
                fee_equal=values["raw"] / values["turnover"],
                lower=lower,
                upper=upper,
                drop_week=excluded(v, "week"),
                drop_symbol=excluded(v, "symbol"),
            )
        )
    return out


def run(root, scores, dest, expected=None):
    manifest()
    rows = [x for g, p in PANELS for x in scan(root, scores, g, p)]
    summary = report(rows)
    require(
        sum(
            1
            for r in rows
            if r["arm"] == "main"
            and r["panel"] == "ny"
            and r["horizon"] == 60
            and r["valid"]
        )
        == 900
    )
    dest.mkdir()
    export(dest / "marks.csv", rows)
    export(dest / "summary.csv", summary)
    print(
        "observations",
        len(rows),
        "missing",
        sum(1 - x["valid"] for x in rows),
        "groups",
        len(summary),
    )
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
