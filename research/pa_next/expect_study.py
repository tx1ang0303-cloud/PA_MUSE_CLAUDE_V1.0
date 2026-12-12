"""Chronological paper admission, never connects to an exchange."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from account import amounts, run
from archive import HERE, utc
from channel import monday, opening, plans, span
from compare import export
from entry_gate import Archive, Observation
from minute import walk
from prepare import universe
from swing_study import cash_cap, history, measures, minute_slice, weekly
from verify_minute import audit


def files(fit, earlier, base, extra, reserved):
    old = json.loads((HERE / "products.json").read_text())
    other = json.loads((HERE / "confirmation.json").read_text())
    held = json.loads((HERE / "reserved.json").read_text())
    if set(old) & set(other) or set(held) & (set(old) | set(other)) or len(held) != 56:
        raise ValueError("invalid split")
    specs = old | other | held
    tables = []
    for year in (2024, 2025, 2026):
        for s, (_, m) in universe().items():
            if year < 2026 and m != "crypto":
                continue
            if year == 2024 and int(specs[s]["listTime"]) >= utc("2025-01-01"):
                continue
            tables.append(
                (year, s, m, False, {2024: fit, 2025: earlier, 2026: base}[year])
            )
    tables.extend((2026, s, "stock", False, extra) for s in other)
    tables.extend(
        (2026, s, {"3": "stock", "1": "crypto"}[spec["instCategory"]], True, reserved)
        for s, spec in held.items()
    )
    return specs, tables


def shadow(specs, tables, opening_mode=False):
    opportunities = []
    history_rows = []
    events = {}
    checks = []
    for year, s, m, held, source in tables:
        a, b, funding = history(source, s)
        signals = (
            opening(b, s, specs[s])
            if opening_mode and m == "stock"
            else plans(b, s, m, specs[s], year)
        )
        usable = 0
        fills = 0
        for g in signals:
            p = g.plan
            bound = cash_cap(a, p.end)
            size = amounts(p, specs[s], 500.0, notional=bound)
            if not size:
                continue
            usable += 1
            opportunities.append((g, year, held, bound))
            e = walk(
                p,
                g.partial,
                float(specs[s]["tickSz"]),
                minute_slice(a, p.end),
                funding,
                "swing",
                owner="system",
                order="capped",
                hours=72,
            )
            if not e:
                continue
            fills += 1
            vr = float(a[a[:, 0].searchsorted(e["entry_time"]), 5])
            e.update(family=g.family, reserved=int(held), turnover=vr)
            if p.key in events:
                raise ValueError("duplicate event")
            events[p.key] = e
            if not held:
                history_rows.append(
                    Observation(
                        p.key,
                        m,
                        g.family,
                        p.side,
                        p.end,
                        e["exit_end"],
                        e["net_r"],
                        e["stress_r"],
                        False,
                        e["missing"] == 0,
                    )
                )
        checks.append(
            dict(
                year=year,
                symbol=s,
                market=m,
                reserved=int(held),
                bars=len(b),
                signals=len(signals),
                liquid=usable,
                fills=fills,
            )
        )
    opportunities.sort(key=lambda r: (r[0].plan.end, r[0].plan.symbol))
    if len({v[0].plan.key for v in opportunities}) != len(opportunities):
        raise ValueError("duplicate signal")
    return opportunities, history_rows, events, checks


def summary(rows, year, cohort):
    left = utc(f"{year}-02-01") // 1000
    right = span(year)[1]
    windows = (
        [left]
        + [
            utc(f"{year}-{m:02}-01") // 1000
            for m in ([7] if year == 2025 else [5, 7, 9])
        ]
        + [right]
    )
    groups = dict(total=rows)
    for i, (l, r) in enumerate(zip(windows, windows[1:])):
        groups[f"b{i + 1}"] = [e for e in rows if l <= e["signal"] < r]
    basket = cohort in ("A25", "B25", "A26", "B26")
    for market in ["crypto"] if year == 2025 or basket else ["stock", "crypto"]:
        groups[market] = [e for e in rows if e["market"] == market]
        if cohort in ("mixed", "full25", "full26"):
            groups["new_" + market] = [e for e in groups[market] if e["reserved"]]
    out = {}
    failed = []
    for name, group in groups.items():
        r = measures(group)
        if not group:
            r.update(net=0.0, stress=0.0, missing=0, red=0, overrun=0, closed_dd=0.0)
        r["over_volume"] = sum(x["participation"] > 1 for x in group)
        r["active_weeks"] = len({monday(x["signal"]) for x in group})
        if (
            name.startswith("new_")
            or (cohort == "reserved" and name in ("crypto", "stock"))
            or (basket and name == "total")
        ):
            r.update(weekly(group, left, right))
        if (
            len(group) < 30
            or min(r["net"], r["stress"]) <= 0
            or r["over_volume"]
            or r["overrun"]
            or r["missing"]
            or ("interval" in r and min(r["interval"][0], r["stress_interval"][0]) <= 0)
        ):
            failed.append(name)
        out[name] = r
    return out, failed


def configuration(args):
    specs, tables = files(args.fit, args.earlier, args.base, args.extra, args.reserved)
    reserve = json.loads((HERE / "reserved.json").read_text())
    a = {s for s, r in reserve.items() if r["instCategory"] == "1"}
    b = json.loads((HERE / "replication.json").read_text())
    known = set(specs) - set(reserve)
    cohorts = [
        (2025, "early", known),
        (2026, "known", known),
        (2026, "mixed", set(specs)),
        (2026, "reserved", set(reserve)),
    ]
    if bool(args.repeat25) != bool(args.repeat26):
        raise ValueError("supply both repeat groups")
    if args.repeat25:
        if set(b) & set(specs) or len(a) != 24 or len(b) != 24:
            raise ValueError("invalid replication")
        specs = specs | b
        tables.extend(
            (2025, s, "crypto", True, args.repeat25) for s in sorted(a | set(b))
        )
        tables.extend((2026, s, "crypto", True, args.repeat26) for s in sorted(b))
        cohorts.extend(
            [
                (2025, "A25", a),
                (2025, "B25", set(b)),
                (2025, "full25", set(specs)),
                (2026, "A26", a),
                (2026, "B26", set(b)),
                (2026, "full26", set(specs)),
            ]
        )
    return specs, tables, cohorts


def study(args):
    specs, tables, cohorts = configuration(args)
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=False)
    chances, records, events, checks = shadow(specs, tables, args.opening)
    export(dest / "universe.csv", checks)
    export(dest / "training.csv", [asdict(r) for r in records])
    export(dest / "shadow.csv", list(events.values()))
    print(
        "usable",
        len(chances),
        "events",
        len(events),
        "training",
        len(records),
        flush=True,
    )
    bank = Archive(records)
    metrics = {}
    for year, cohort, symbols in cohorts:
        start = utc(f"{year}-02-01") // 1000
        candidates = []
        scored = []
        caps = {}
        for g, y, new, bound in chances:
            p = g.plan
            if y != year or p.end < start or p.symbol not in symbols:
                continue
            score = bank.score(p.end, p.market, g.family, p.side)
            candidates.append(p)
            caps[p.key] = bound
            scored.append(
                dict(
                    asdict(p),
                    family=g.family,
                    partial=g.partial,
                    edge=g.edge,
                    origin=g.origin,
                    upper=g.top,
                    lower=g.bottom,
                    reserved=int(new),
                    volume_cap=bound,
                    asof=score.asof,
                    last_close=score.last_close,
                    state=score.state,
                    mean=int(score.accepts(p.end, p.market, g.family, p.side, "mean")),
                    robust=int(score.accepts(p.end, p.market, g.family, p.side)),
                )
            )
        export(dest / (cohort + "_scored.csv"), scored)
        for policy in ("all", "mean", "robust"):
            label = cohort + "_" + policy + "_bounded"
            queue = [
                p
                for p, r in zip(candidates, scored, strict=True)
                if policy == "all" or r[policy]
            ]
            rows, d, changes, counts = run(
                queue, specs, lambda p: events.get(p.key), "bounded", caps=caps
            )
            for r in rows:
                r["participation"] = (
                    r["qty"]
                    * float(specs[r["symbol"]]["ctVal"])
                    * r["entry"]
                    / r["turnover"]
                )
            export(dest / (label + ".csv"), rows)
            export(dest / (label + "_decisions.csv"), d)
            export(dest / (label + "_changes.csv"), changes)
            sections, failed = summary(rows, year, cohort)
            metric = dict(
                account=counts,
                sections=sections,
                failed=failed,
                states=dict(Counter(r["state"] for r in scored)),
            )
            metric["reconstruction"] = audit(dest, label, metric, specs)
            metrics[label] = metric
            x = sections["total"]
            print(
                label,
                len(queue),
                len(rows),
                round(x["net"], 3),
                round(x["stress"], 3),
                flush=True,
            )
    export(dest / "evidence.csv", [asdict(bank.cache[k]) for k in sorted(bank.cache)])
    (dest / "expectancy.json").write_text(
        json.dumps(metrics, indent=1, allow_nan=False)
    )


def parse():
    a = argparse.ArgumentParser()
    for k in ("fit", "earlier", "base", "extra", "reserved", "dest"):
        a.add_argument(k, type=Path)
    for k in ("repeat25", "repeat26"):
        a.add_argument("--" + k, type=Path)
    a.add_argument("--opening", action="store_true")
    return a.parse_args()


if __name__ == "__main__":
    study(parse())
