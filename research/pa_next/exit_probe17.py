"""Supplementary diagnostics, using the same frozen swing-model candidate set."""

import json
import math
from dataclasses import asdict
from functools import lru_cache

from allocation import Scored
from channel import monday
from compare import export, loadcsv
from floor_probe import readplan
from minute import walk
from stage_inputs import config, parse
from stage_study import linked, load, portfolio, specs
from swing_study import history, minute_slice
from verify_minute import require


def probe(args):
    src = args.dest
    base = args.study
    out = args.output
    out.mkdir()
    meta = specs()
    rows, events = load(src)
    observed = {r["key"]: r for r in rows}
    scores = loadcsv(base / "decisions.csv")
    cache = {(y, s): folder for y, s, _, _, folder, _, _ in config(args)}

    @lru_cache(maxsize=20)
    def prices(y, s):
        a, _, funding = history(cache[y, s], s)
        return a, funding

    report = {}
    for year in (2025, 2026):
        included = [
            r for r in scores if int(r["year"]) == year and int(r["swing_score"]) > 0
        ]
        caps = {r["key"]: float(observed[r["key"]]["volume_cap"]) for r in included}
        plans = [readplan(observed[r["key"]]) for r in included]
        weighted = [
            Scored(
                **asdict(p),
                asof=monday(p.end),
                grade=int(r["swing_score"]),
                model="swing",
            )
            for p, r in zip(plans, included, strict=True)
        ]
        frozen = loadcsv(base / f"{year}_full_swing_swing_batch.csv")
        for mode in ("swing", "trim", "milestone", "ladder"):
            if mode in ("swing", "trim"):
                paths = events["staged" if mode == "trim" else "swing"]
            else:
                paths = {}
                for p in plans:
                    r = observed[p.key]
                    a, f = prices(year, p.symbol)
                    e = walk(
                        p,
                        float(r["partial"]),
                        float(meta[p.symbol]["tickSz"]),
                        minute_slice(a, p.end),
                        f,
                        "swing",
                        owner="system",
                        order="capped",
                        hours=72,
                        funding_guard=True,
                        premise=float(r["edge"]),
                        stage_rule=mode,
                    )
                    require(bool(e) == (p.key in events["swing"]))
                    if e:
                        e.update(
                            family=r["family"],
                            reserved=int(r["reserved"]),
                            fresh=int(r["fresh"]),
                            turnover=float(a[a[:, 0].searchsorted(e["entry_time"]), 5]),
                        )
                        paths[p.key] = e
            for label, seq in [("grade", weighted), ("room", plans)]:
                name = f"{year}_{label}_{mode}"
                info, ledger = portfolio(
                    out, year, name, seq, paths, meta, caps, "batch", "full"
                )
                if label == "grade" and mode == "swing":
                    require(
                        (out / (name + ".csv")).read_bytes()
                        == (base / f"{year}_full_swing_swing_batch.csv").read_bytes()
                    )
                report[name] = info
            if mode != "swing":
                matched = [dict(paths[r["key"]], risk=float(r["risk"])) for r in frozen]
                pairs = linked(matched, events)
                export(out / f"{year}_{mode}_matched.csv", pairs)
                report[f"{year}_grade_{mode}"]["matched"] = {
                    "change": math.fsum(x["net"] for x in pairs),
                    "change_stress": math.fsum(x["stress"] for x in pairs),
                    "old_red": sum(r["old_red"] for r in pairs),
                    "new_red": sum(r["new_red"] for r in pairs),
                    "giveback_change": math.fsum(
                        (r["new_giveback_r"] - r["old_giveback_r"]) * r["risk"]
                        for r in pairs
                    ),
                }
    (out / "results.json").write_text(json.dumps(report, indent=1, allow_nan=False))


if __name__ == "__main__":
    probe(parse(probe=True))
