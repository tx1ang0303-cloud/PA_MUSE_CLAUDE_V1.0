"""Matched clocks, two exit paths, three ways to prioritize pending intents."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from account import run
from archive import HERE, utc
from channel import monday, span
from compare import export, loadcsv
from entry_gate import Archive, Observation
from expect_study import summary
from floor_probe import readplan
from queue_probe import decode, paired
from stage_rank import FEATURES, Record, train
from swing_study import weekly
from verify_minute import audit, require


def specs():
    out = {}
    for f in ("products", "confirmation", "reserved", "replication", "untouched"):
        info = json.loads((HERE / (f + ".json")).read_text())
        require(not set(out) & set(info))
        out.update(info)
    return out


def load(folder):
    events = {}
    for name in ("swing", "staged"):
        bykey = {}
        for row in loadcsv(folder / (name + ".csv")):
            if name == "staged":
                floor = row.pop("floor_r")
            obj = decode(row)
            obj["fresh"] = int(obj["fresh"])
            if name == "staged":
                obj["floor_r"] = float(floor) if floor else None
                obj["trim"] = int(obj["trim"])
                obj["milestone"] = int(obj["milestone"])
            require(obj["key"] not in bykey)
            bykey[obj["key"]] = obj
        events[name] = bykey
    require(events["swing"].keys() == events["staged"].keys())
    return loadcsv(folder / "observations.csv"), events


def vector(row):
    return tuple(float(row["pa_" + name]) for name in FEATURES)


def evaluate(source, dest):
    rows, events = load(source)
    known = defaultdict(list)
    legacy = []
    for r in rows:
        key = r["key"]
        if key in events["swing"] and not int(r["reserved"]):
            for method, bank in events.items():
                trade = bank[key]
                known[method].append(
                    Record(
                        key,
                        r["market"],
                        int(r["end"]),
                        trade["exit_end"],
                        False,
                        vector(r),
                        trade["stress_r"],
                        trade["missing"],
                    )
                )
            ref = events["swing"][key]
            legacy.append(
                Observation(
                    key,
                    r["market"],
                    r["family"],
                    int(r["side"]),
                    int(r["end"]),
                    ref["exit_end"],
                    ref["net_r"],
                    ref["stress_r"],
                    False,
                    ref["missing"] == 0,
                )
            )
    old = Archive(legacy)
    models = {}
    scored = []
    groups = defaultdict(dict)
    limits = {}
    for r in rows:
        year = int(r["year"])
        if year < 2025 or int(r["end"]) < utc(f"{year}-02-01") // 1000:
            continue
        p = readplan(r)
        limits[p.key] = float(r["volume_cap"])
        wk = monday(p.end)
        base = old.score(p.end, p.market, r["family"], p.side).accepts(
            p.end, p.market, r["family"], p.side
        )
        scores = dict(
            key=p.key,
            year=year,
            signal=p.end,
            asof=wk,
            market=p.market,
            side=p.side,
            family=r["family"],
            fresh=r["fresh"],
            reserved=r["reserved"],
            strict=int(base),
        )
        if base:
            groups[(year, "strict")][p.key] = p
        for method in ("swing", "staged"):
            name = wk, p.market, method
            if name not in models:
                models[name] = train(known[method], *name)
            model = models[name]
            avg, se, order = (
                model.predict(p, vector(r)) if model else (None, None, None)
            )
            scores.update(
                {
                    method + "_avg": avg,
                    method + "_se": se,
                    method + "_score": order.grade if order else 0,
                }
            )
            if order:
                groups[(year, method)][p.key] = order
                if method == "staged":
                    groups[(year, "room")][p.key] = p
        scored.append(scores)
    export(dest / "decisions.csv", scored)
    export(
        dest / "models.csv",
        [
            dict(
                asof=t,
                market=m,
                method=method,
                n=v.size if v else 0,
                weeks=v.weeks if v else 0,
                last_signal=v.last_signal if v else None,
                last_close=v.last_settlement if v else None,
            )
            for (t, m, method), v in models.items()
        ],
    )
    return groups, events, limits


def part(rows, year):
    from swing_study import measures

    info = measures(rows)
    info.update(weekly(rows, utc(f"{year}-02-01") // 1000, span(year)[1]))
    info.update(
        above_tenth=sum(e["participation"] > 0.1 for e in rows),
        over_volume=sum(e["participation"] > 1 for e in rows),
        trimmed=sum(e.get("trim", 0) > 0 for e in rows),
        locked=sum(e.get("floor_r") is not None for e in rows),
        breached=sum(
            e.get("floor_r") is not None and e["stress_r"] < e["floor_r"] - 1e-9
            for e in rows
        ),
        peak_one_red=sum(e["peak_r"] >= 1 and e["net_r"] < 0 for e in rows),
        peak_one=sum(e["peak_r"] >= 1 for e in rows),
    )
    return info


def fail(section):
    return (
        section["n"] < 30
        or min(section["net"], section["stress"]) <= 0
        or min(section["interval"][0], section["stress_interval"][0]) <= 0
        or any(
            section[k]
            for k in ("overrun", "stress_overrun", "missing", "over_volume", "breached")
        )
    )


def portfolio(
    dest, year, label, seq, events, meta, caps, queue, cohort, *, side_limits=None
):
    rows, decisions, changes, counts = run(
        seq,
        meta,
        lambda p: events.get(p.key),
        queue,
        caps=caps,
        side_limits=side_limits,
    )
    for r in rows:
        r["participation"] = (
            r["qty"] * float(meta[r["symbol"]]["ctVal"]) * r["entry"] / r["turnover"]
        )
    sections, failed = summary(rows, year, "full" + str(year)[-2:])
    for key in ("total", "crypto", "stock"):
        if key not in sections:
            continue
        q = [e for e in rows if key == "total" or e["market"] == key]
        sections[key].update(part(q, year))
        if fail(sections[key]):
            failed.append(key)
        if key != "total" and cohort == "full":
            for group in ("prior", "fresh"):
                a = [
                    r
                    for r in q
                    if r["reserved"] and r["fresh"] == int(group == "fresh")
                ]
                name = group + "_" + key
                sections[name] = part(a, year)
                if fail(sections[name]):
                    failed.append(name)
    for k, v in sections.items():
        if v.get("stress_overrun"):
            failed.append(k)
    info = dict(account=counts, sections=sections, failed=sorted(set(failed)))
    for suffix, data in (("", rows), ("_decisions", decisions), ("_changes", changes)):
        export(dest / (label + suffix + ".csv"), data)
    info["audit"] = audit(dest, label, info, meta)
    x = sections["total"]
    print(
        label,
        x["n"],
        round(x["net"], 3),
        round(x["stress"], 3),
        sections.get("stock", {}).get("n", 0),
        x["trimmed"],
        x["breached"],
        counts["swaps"],
        flush=True,
    )
    return info, rows


def linked(rows, events):
    # Fixed purchases and risk; account capital and slot reuse deliberately not re-optimized.
    out = []
    for r in rows:
        ref = events["swing"][r["key"]]
        require(ref["entry_time"] == r["entry_time"] and ref["entry"] == r["entry"])
        row = dict(
            key=r["key"], signal=r["signal"], risk=r["risk"], trim=int(r["trim"] > 0)
        )
        for field in ("net_r", "stress_r", "giveback_r", "red", "overrun", "peak_r"):
            row["old_" + field] = ref[field]
            row["new_" + field] = r[field]
        row.update(
            net=r["risk"] * (r["net_r"] - ref["net_r"]),
            stress=r["risk"] * (r["stress_r"] - ref["stress_r"]),
        )
        out.append(row)
    return out


def study(source, dest, shuffle):
    dest.mkdir()
    meta = specs()
    groups, events, caps = evaluate(source, dest)
    fresh = set(json.loads((HERE / "untouched.json").read_text()))
    earlier = set(json.loads((HERE / "reserved.json").read_text())) | set(
        json.loads((HERE / "replication.json").read_text())
    )
    results = {}
    for year in (2025, 2026):
        cases = [
            ("strict", "swing", "batch"),
            ("strict", "staged", "batch"),
            ("swing", "swing", "batch"),
            ("room", "staged", "batch"),
            ("staged", "staged", "fifo"),
            ("staged", "staged", "bounded"),
            ("staged", "staged", "batch"),
        ]
        for cohort in ("full", "original", "prior", "fresh"):
            for admission, exit_rule, policy in (
                cases if cohort == "full" else cases[-1:]
            ):
                name = f"{year}_{cohort}_{admission}_{exit_rule}_{policy}"
                seq = [
                    p
                    for p in groups[year, admission].values()
                    if cohort == "full"
                    or (cohort == "fresh" and p.symbol in fresh)
                    or (cohort == "prior" and p.symbol in earlier)
                    or (cohort == "original" and p.symbol not in fresh)
                ]
                info, rows = portfolio(
                    dest, year, name, seq, events[exit_rule], meta, caps, policy, cohort
                )
                if admission == "staged" and policy == "batch":
                    links = linked(rows, events)
                    export(dest / (name + "_paired.csv"), links)
                    info["paired"] = dict(
                        net=math.fsum(r["net"] for r in links),
                        stress=math.fsum(r["stress"] for r in links),
                        **weekly(links, utc(f"{year}-02-01") // 1000, span(year)[1]),
                    )
                results[name] = info
        (dest / "results.json").write_text(
            json.dumps(results, indent=1, allow_nan=False)
        )
    if shuffle:
        for year in (2025, 2026):
            seq = list(groups[year, "staged"].values())
            sample = [paired(seq, meta, events["staged"], caps, i) for i in range(64)]
            export(dest / f"{year}_arrival.csv", sample)
            print(year, "arrival complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source", type=Path)
    cli.add_argument("dest", type=Path)
    cli.add_argument("--shuffle", action="store_true")
    args = cli.parse_args()
    study(args.source, args.dest, args.shuffle)
