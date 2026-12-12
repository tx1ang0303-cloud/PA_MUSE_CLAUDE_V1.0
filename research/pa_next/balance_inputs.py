"""Public-only shadow labels and portable slices for the direction study."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from archive import HERE, utc
from breadth import Context
from compare import export, loadcsv
from floor_probe import readplan
from regime_study import caches, layout, replay
from stage_inputs import one
from swing_study import cash_cap
from verify_minute import require, same


def metadata(config, e, f, g):
    meta, d, items, folders = caches(config)
    cohort = {s: ("D" if s in d else "prior") for s in meta}
    for letter, folder, num in [("E", e, 58), ("F", f, 62), ("G", g, 34)]:
        new = json.loads((HERE / f"cohort_{letter.lower()}.json").read_text())
        require(len(new) == num and not set(new) & meta.keys())
        meta.update(new)
        for s in new:
            folders[2026, s] = folder
            cohort[s] = letter
    return meta, cohort, folders


def shadow(job):
    y, s, folder, params, rows = job
    prices = np.load(folder / (s + ".npy"), mmap_mode="r")
    with np.load(folder / (s + ".npz")) as z:
        f = z["funding"]
    result = []
    for row in rows:
        p = readplan(row)
        same(cash_cap(prices, p.end), row["volume_cap"])
        lo, hi = f[:, 0].searchsorted([p.end - 28800, p.end + 74 * 3600])
        e = replay(p, row, {s: params}, set(), prices, f[lo:hi], rule="reserve")
        if e:
            result.append(
                {
                    k: e[k]
                    for k in (
                        "key",
                        "signal",
                        "market",
                        "entry_time",
                        "entry",
                        "exit_end",
                        "stress_r",
                        "missing",
                    )
                }
            )
    return result


def labels(config, out, jobs):
    out.mkdir()
    meta, hold, items, folders = caches(config)
    allowed = {s for y, s, m, h, *other in items if not h}
    batches = defaultdict(list)
    for row in loadcsv(config.dest / "observations.csv"):
        require((row["symbol"] in allowed) == (int(row["reserved"]) == 0))
        if not int(row["reserved"]):
            batches[int(row["year"]), row["symbol"]].append(row)
    todo = [
        (y, s, folders[y, s], meta[s], rows) for (y, s), rows in sorted(batches.items())
    ]
    bank = []
    with ProcessPoolExecutor(jobs) as pool:
        for rows in pool.map(shadow, todo):
            bank.extend(rows)
    known = {
        r["key"]: r
        for r in loadcsv(config.dest / "swing.csv")
        if not int(r["reserved"])
    }
    require(len(bank) == len(known) and {r["key"] for r in bank} == set(known))
    swing = []
    for row in bank:
        prev = known[row["key"]]
        for k in ("entry_time", "entry", "signal"):
            same(row[k], prev[k])
        swing.append({k: prev[k] for k in row})
    export(out / "swing.csv", swing)
    export(out / "reserve.csv", bank)
    print(
        "matched training set",
        len(bank),
        len(allowed),
        sum(e["missing"] > 0 for e in bank),
    )


def observations(config, prev, e, f, g, out):
    meta, cohorts, folders = metadata(config, e, f, g)
    require(len(meta) == 437)
    ctx = {}
    for r in loadcsv(prev / "history18/breadth.csv"):
        b = Context(
            **{k: v if k == "market" else int(v) for k, v in r.items() if k != "state"}
        )
        ctx[b.stamp, b.market] = b.state()
    early = loadcsv(config.dest / "observations.csv")
    fields = list(early[0])
    rows = (
        early
        + loadcsv(config.confirm / "holdout.csv")
        + loadcsv(prev / "inputs19/e_scored.csv")
        + loadcsv(prev / "extra20/f_scored.csv")
    )
    legacy = {
        r["key"]: int(r["swing_score"])
        for r in loadcsv(config.confirm / "decisions.csv")
    }
    checks = {r["symbol"]: r for r in json.loads((g / "checks.json").read_text())}
    require(set(checks) == {s for s, h in cohorts.items() if h == "G"})
    for s, k in checks.items():
        spec = meta[s]
        # OPN archives begin five minutes after listing. Use observed data only.
        require(
            spec["instCategory"] == "1"
            and k["first"] - int(spec["listTime"]) // 1000 == (300 if s == "OPN" else 0)
            and k["last"] + 60 == utc("2026-12-01") // 1000
        )
        group = (2026, s, "crypto", True, g, spec, True)
        rows.extend(one(group, features_only=True)[0])
    norm = []
    for r in rows:
        p = readplan(r)
        y = int(r["year"])
        entry = int(utc(f"{y}-02-01") // 1000)
        tradable = y >= 2025 and p.end >= entry
        cohort = cohorts[p.symbol]
        if cohort not in ("prior", "D") and not tradable:
            continue
        if cohort != "prior":
            require(int(r["reserved"]) == 1)
        rec = {k: r[k] for k in fields}
        known = None
        if tradable and cohort != "G":
            known = int(r["rating"]) if cohort in ("E", "F") else legacy[p.key]
        rec.update(
            period=y,
            cohort=cohort,
            state=ctx.get((p.end, p.market)),
            prior_grade=known,
            evaluate=int(tradable),
        )
        norm.append(rec)
    norm.sort(key=lambda r: (int(r["end"]), r["symbol"]))
    require(len(norm) == len({r["key"] for r in norm}))
    export(out / "universe.csv", norm)
    (out / "specs.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(
        "observable candidates incl warmup",
        len(norm),
        "G",
        sum(r["cohort"] == "G" for r in norm),
    )


def slices(config, e, f, g, out, selected):
    meta, cohorts, folders = metadata(config, e, f, g)
    blocks = defaultdict(list)
    for row in loadcsv(out / "universe.csv"):
        if row["key"] in selected:
            blocks[int(row["year"]), row["symbol"]].append(row)
    require(len(selected) == sum(map(len, blocks.values())))
    arrays = {}
    for (y, s), rows in sorted(blocks.items()):
        source = folders[y, s]
        a = np.load(source / (s + ".npy"), mmap_mode="r")
        with np.load(source / (s + ".npz")) as z:
            f = z["funding"]
        mask = np.zeros(len(a), dtype=bool)
        for r in rows:
            p = readplan(r)
            same(cash_cap(a, p.end), r["volume_cap"])
            lo, hi = f[:, 0].searchsorted([p.end - 28800, p.end + 74 * 3600])
            event = replay(p, r, meta, set(), a, f[lo:hi], rule="reserve")
            end = event["exit_end"] if event else p.expiry + 60
            i, j = a[:, 0].searchsorted([p.end - 900, end])
            if not np.array_equal(a[i:j, 0], np.arange(p.end - 900, end, 60)):
                raise ValueError("incomplete execution window " + p.key)
            mask[i:j] = True
        prefix = str(y) + "_" + s
        arrays[prefix] = np.array(a[mask])
        arrays[prefix + "_rates"] = f
    np.savez(out / "minutes.npz", **arrays)
    print(
        "slices",
        len(selected),
        len(blocks),
        sum(len(v) for k, v in arrays.items() if not k.endswith("_rates")),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("paths", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    cli.add_argument("--assemble", nargs=4, type=Path, metavar=("PREV", "E", "F", "G"))
    args = cli.parse_args()
    if args.assemble:
        from balance_gate import grade

        prev, e, f, g = args.assemble
        cfg = layout(args.paths)
        observations(cfg, prev, e, f, g, args.out)
        table = grade(args.out)
        selected = {r["key"] for r in table if r["any"]}
        slices(cfg, e, f, g, args.out, selected)
    else:
        labels(layout(args.paths), args.out, args.jobs)
