"""Independent liquidity gate counts. Below-capacity diagnostics never feed execution."""

import sys
from collections import Counter
from decimal import ROUND_CEILING
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from compare import export, loadcsv
from cushion_panel import at, attach, manifest, quotes
from liquid_study import limit
from opening_paths import read
from opening_range import MARKETS, calendar
from payoff_study import ranking
from probe_signal import feature_rows
from room_features import extract as evidence
from room_forecast import decisions
from room_review import keyed, verify_fit
from room_transfer import ORIGINS, fitted
from route_signal import extract, routes
from verify_minute import require, same


def rerank(pa, fresh):
    dates = list(calendar())
    prior = set()
    for tag in ("combined", "result", "outside"):
        prior.update(
            (int(v["session"]), v["symbol"]) for v in loadcsv(pa / tag / "signals.csv")
        )
    sums = {}
    group = {}
    for tag in ("source", "transfer"):
        meta, bars = quotes(pa / tag)
        for s, a in bars.items():
            require(s not in sums)
            group.setdefault((tag, meta[s]["market"]), []).append(s)
            series = sums[s] = []
            for begin, end in dates:
                u = at(a, begin, end)
                ok = len(u) == (end - begin) // 900 and u[:, 2].max() > u[:, 3].min()
                series.append(fsum(u[:, 5]) if ok else 0.0)
    ranks = loadcsv(fresh / "rank.csv")
    seen = set()
    i = 0
    for j, (a, b) in enumerate(dates):
        if a < ORIGINS[0]:
            continue
        require(j >= 10)
        for market in MARKETS:
            first = {}
            allnames = []
            for tag in ("source", "transfer"):
                candidates = []
                for s in group[tag, market]:
                    recent = sums[s][j - 10 : j]
                    if min(recent) > 0:
                        candidates.append((-fsum(recent), s))
                first.update({s: p for p, (_, s) in enumerate(sorted(candidates), 1)})
                allnames += candidates
            pos = 0
            for p, (neg, s) in enumerate(sorted(allnames), 1):
                if first[s] <= 24:
                    continue
                pos += 1
                r = ranks[i]
                i += 1
                require(
                    (a, s) not in prior
                    and (a, s) not in seen
                    and r["symbol"] == s
                    and r["market"] == market
                )
                seen.add((a, s))
                for col, n in zip(
                    ["session", "rank", "original_rank", "combined_rank", "prior"],
                    [a, pos, first[s], p, -neg],
                    strict=True,
                ):
                    same(r[col], n)
                if pos == 24:
                    break
    require(i == len(ranks) == len(seen))
    require(
        all(
            (int(r["session"]), r["symbol"]) in seen
            for r in loadcsv(fresh / "signals.csv")
        )
    )
    return i


def inspect(root, fresh, src, tape):
    db = read(fresh)
    table = keyed(loadcsv(fresh / "signals.csv"))
    plans = {}
    prefix = {}
    checks = []
    for k, r in table.items():
        p = ranking(r, "floor")
        a, _ = tape.prices("range", p.symbol)
        z = at(a, p.end - 900, p.end)
        require(np.array_equal(z[:, 0], np.arange(p.end - 900, p.end, 60)))
        q = z[:, 5]
        require(np.isfinite(q).all() and min(q) >= 0)
        second = sorted(q)[1]
        cap = 0 if q[-1] == 0 else second * 0.1
        same(cap, limit(z, p.end))
        require((cap >= 90) == (k in db.plans))
        info = tape.meta[p.symbol]
        lot = D(info["lotSz"])
        m = 2 * lot * (D(info["minSz"]) / lot).to_integral_value(rounding=ROUND_CEILING)
        required = m * D(info["ctVal"]) * D(str(p.entry)) * D("1.001")
        reason = (
            "stale"
            if q[-1] == 0
            else "sparse"
            if second == 0
            else "small"
            if cap < 90
            else "pass"
        )
        checks.append(
            {
                "key": k,
                "market": p.market,
                "symbol": p.symbol,
                "reason": reason,
                "last": q[-1],
                "second": second,
                "cap": cap,
                "minimum": str(required),
                "two_lots": int(required <= D(str(cap))),
            }
        )
        if cap > 0:
            plans[k] = p
            prefix[k] = at(a, p.end - 2700, p.end - 900)
    proxy = SimpleNamespace(plans=plans, table={k: table[k] for k in plans})
    train, labels = fitted(root / "fit")
    scored, _ = decisions(evidence(src, tape, proxy), labels, training=train)
    flags = feature_rows(tape, proxy, {r["key"] for r in scored if r["positive"]})
    features = keyed(extract(proxy, src, tape, prefix, keyed(flags)))
    for k, row in keyed(loadcsv(fresh / "structure.csv")).items():
        require(row == {key: str(val) for key, val in features[k].items()})
    for row in checks:
        f = features.get(row["key"])
        row["passes_signal"] = int(routes(f, raw=False)["turn_only"]) if f else ""
    return checks


def run(root, fresh, dest, expected=None):
    manifest()
    dest.mkdir()
    print("ranks", rerank(root / "prior" / "pa48", fresh), flush=True)
    fit = verify_fit(
        keyed(loadcsv(fresh / "evidence.csv")),
        loadcsv(fresh / "snapshots.csv"),
        keyed(loadcsv(root / "fit" / "evidence.csv")),
        keyed(loadcsv(root / "fit" / "resolved.csv")),
    )
    export(dest / "fit.csv", fit)
    with TemporaryDirectory() as work:
        src = Path(work) / "new"
        attach(root, src)
        with StudyTape(src) as tape:
            checks = inspect(root, fresh, src, tape)
    export(dest / "liquidity.csv", checks)
    print(
        Counter(
            (x["market"], x["reason"], x["two_lots"], x["passes_signal"])
            for x in checks
        )
    )
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
