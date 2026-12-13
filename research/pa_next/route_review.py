"""Reconstruct PA55 decisions from unsigned candles independently of the classifier."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal as D
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from chain_study import iso
from compare import export, loadcsv
from fade_review import reconcile
from opening_paths import read
from opening_review import independent_cost
from pair_review import idx, pick
from route_signal import BASE, EXIT, NAMES, admissions, manifest, scenarios
from route_study import read_paths, subset
from step_paths import panels
from step_review import checks
from step_study import origin
from verify_minute import require, same


def reconstruct(p, pre, minute, edge):
    s = p.end
    require(len(pre) == 3 and len(minute) == 45)
    require(
        list(minute[:, 0]) == list(range(s - 2700, s, 60))
        and list(pre[:, 0]) == list(range(s - 3600, s - 900, 900))
    )
    buy = p.side == 1
    impulse = any(
        (c > max(o, edge) if buy else c < min(o, edge))
        and p.side * (2 * D(str(c)) - D(str(h)) - D(str(l))) >= 0
        for _, o, h, l, c, _ in pre
    )
    bad = all((o > c if buy else o < c) for _, o, h, l, c, _ in pre)
    c = pre[:, 4]
    pressure = bad and (c[0] > c[1] > c[2] if buy else c[0] < c[1] < c[2])
    active = all(q[5] > 0 for q in minute)
    seq = []
    if active:
        peak = [max(minute[t : t + 5, 2]) for t in range(0, 45, 5)]
        trough = [min(minute[t : t + 5, 3]) for t in range(0, 45, 5)]
        for i in range(1, 8):
            top = peak[i - 1] < peak[i] >= peak[i + 1]
            floor = trough[i - 1] > trough[i] <= trough[i + 1]
            if top and floor:
                seq = []
                continue
            if not (top or floor):
                continue
            if not seq or seq[-1][0] != top:
                seq.append((top, i))
            elif (
                peak[i] >= peak[seq[-1][1]] if top else trough[i] <= trough[seq[-1][1]]
            ):
                seq[-1] = (top, i)
    wave = False
    if len(seq) >= 3 and seq[-1][0] != buy:
        a, b, r = [j for _, j in seq[-3:]]
        last = minute[-1, 4]
        if buy:
            wave = (
                trough[a] <= trough[r] <= edge
                and last > edge
                and last > peak[b]
                and last > minute[-5, 1]
            )
        else:
            wave = (
                peak[a] >= peak[r] >= edge
                and last < edge
                and last < trough[b]
                and last < minute[-5, 1]
            )
    return (
        int(impulse),
        int(pressure),
        int(active),
        int(wave),
        " ".join(str(v) for _, v in seq[-3:]),
    )


def independent(flags, scope, pool, start):
    dest = {name: set() for name in NAMES}
    for k, f in flags.items():
        if int(f["stamp"]) < start or (pool == "reserve") != (int(f["rank"]) >= 13):
            continue
        pos = scope != "both" or f["positive"] == "1"
        both = f["breakout"] == "1" and f["second"] == "1"
        trending = f["family"] == "continuation"
        strong = f["impulse"] == "1" if trending else f["pressure"] == "0"
        test = f["breakout" if trending else "second"] == "1"
        if pos:
            dest["prior_only"].add(k)
            if test:
                dest["simple"].add(k)
            if both:
                dest[BASE].add(k)
                dest["trend_only"].add(k)
                dest["turn_only"].add(k)
                if strong:
                    dest["strict"].add(k)
            if strong and test:
                dest["trend_only" if trending else "turn_only"].add(k)
            if both or (strong and test):
                for a in ("split", "split_mid", "split_mix", "wave", "independent"):
                    dest[a].add(k)
        if (
            f["structure"] == "1"
            and f["pressure"] == "0"
            and "1" in (f["breakout"], f["second"])
        ):
            dest["independent"].add(k)
            if pos:
                dest["wave"].add(k)
    for suffix in ("mid", "mix", "safe"):
        dest["turn_" + suffix] = dest["turn_only"].copy()
        dest["strict_" + suffix] = dest["strict"].copy()
    require(dest == admissions(flags.values(), scope, pool, start))
    return dest


def verify_rows(src, prior, prefix, flags, old):
    db = read(prior)
    require(db.plans.keys() == flags.keys() == old.keys())
    with np.load(src / "sessions.npz") as z:
        full = dict(z)
    with np.load(prefix / "prefix.npz") as archive, StudyTape(src) as tape:
        for k, p in db.plans.items():
            f = flags[k]
            require(all(f[col] == v for col, v in old[k].items()))
            edge = float(db.table[k]["edge"])
            a, _ = tape.prices("range", p.symbol)
            j = a[:, 0].searchsorted(p.end)
            minute = np.vstack([archive[k], a[j - 15 : j]])
            m = full[p.symbol]
            i = m[:, 0].searchsorted(p.end)
            candles = m[i - 4 : i]
            for r, chunk in zip(candles[1:], minute.reshape(3, 15, 6), strict=True):
                q = chunk[chunk[:, 5] > 0]
                require(len(q) > 0)
                require(
                    np.allclose(
                        r[1:5],
                        [q[0, 1], max(q[:, 2]), min(q[:, 3]), q[-1, 4]],
                        rtol=1e-10,
                        atol=1e-12,
                    )
                )
            result = reconstruct(p, candles[:-1], minute, edge)
            require(
                tuple(str(x) for x in result)
                == tuple(
                    f[x]
                    for x in ("impulse", "pressure", "active", "structure", "turns")
                )
            )
    return db


def attribution(x, e, b, f, fee):
    gross, charge = independent_cost(dict(e, units=float(x["units"])), fee)
    carry = float(x["risk"]) * e["carry_r"]
    net = float(x["net"])
    same(net, gross - charge - carry)
    first = bool(e["first"])
    added = x["key"] not in b
    matched = float(b[x["key"]]["net"]) if not added else 0.0
    return {
        "key": x["key"],
        "market": x["market"],
        "symbol": x["symbol"],
        "family": f["family"],
        "time": x["entry_time"],
        "side": x["side"],
        "new": int(added),
        "base": matched,
        "gross": gross,
        "cost": charge,
        "carry": carry,
        "net": net,
        "stress": x["stress"],
        "first": int(first),
        "second": int(e["reason"] in ("target", "gap_target")),
        "worse": int(net < min(0.0, matched) - 1e-8),
        "flip": int(float(x["peak"]) > 1e-8 and net < 0),
        "giveback": max(0.0, float(x["peak"]) - max(0, net)),
        "pressure": f["pressure"],
        "impulse": f["impulse"],
        "structure": f["structure"],
        "both": f["both"],
    }


def panel(root, prefix, run, name, src, prior, out, origins, folder):
    out.mkdir()
    flags = idx(loadcsv(run / "structure.csv"), "key")
    db = verify_rows(
        src, prior, prefix, flags, idx(loadcsv(folder / "signals52.csv"), "key")
    )
    bank = read_paths(root, name)
    tables = defaultdict(list)
    for scope, pools in subset(name):
        for pool in pools:
            start, end = origin(scope, pool, origins)
            keys = independent(flags, scope, pool, start[0])
            books = {
                p.stem: loadcsv(p) for p in sorted((run / scope / pool).glob("*.csv"))
            }
            reconcile(root / "full" / name / scope / pool, books)
            tag = {"scope": scope, "sample": pool}
            tables["gates"].extend(
                dict(**tag, **x)
                for x in checks(
                    books,
                    bank,
                    pool,
                    start,
                    flags,
                    scope,
                    controls=BASE,
                    experiments=scenarios,
                    admission=keys,
                )
            )
            for row in books["accounts"]:
                arm = row["variant"]
                fee = int(row["fee"])
                ledger = row["ledger"]
                base = idx(
                    pick(books["trades"], variant=BASE, fee=fee, ledger="solo"), "key"
                )
                label = {"variant": arm, "fee": fee, "ledger": ledger}
                tx = pick(books["trades"], **label)
                txkeys = {x["key"] for x in tx}
                slices = []
                for x in tx:
                    key = x["key"]
                    require(
                        key in keys[arm] and int(x["entry_time"]) >= db.plans[key].end
                    )
                    e = bank[arm][key]
                    part = attribution(x, e, base, flags[key], fee)
                    slices.append(part)
                    tables["orders"].append(dict(**tag, **label, **part))
                same(row["net"], fsum(x["net"] for x in slices))
                same(row["extra_stop"], fsum(float(x["stress"]) for x in slices))
                if arm != BASE:
                    same(row["new"], fsum(x["net"] for x in slices if x["new"]))
                if arm not in EXIT and arm != BASE:
                    same(row["path"], 0)
                if arm == "split" and ledger == "solo":
                    same(row["original"], fsum(float(x["net"]) for x in base.values()))
                if fee != 14 or ledger != "solo":
                    continue
                raw = {
                    k
                    for k, f in flags.items()
                    if start[0] <= int(f["stamp"]) < end
                    and (int(f["rank"]) > 12) == (pool == "reserve")
                }
                chosen = keys[arm]
                bounds = (
                    [t for t in origins if start[0] <= t < end]
                    if pool != "recent"
                    else [start[0]]
                )
                for a, b in zip(bounds, bounds[1:] + [end], strict=True):
                    month = {k for k in raw if a <= int(flags[k]["stamp"]) < b}
                    actual = month & txkeys
                    group = [x for x in slices if x["key"] in actual]
                    tables["flow"].append(
                        dict(
                            **tag,
                            variant=arm,
                            start=iso(a),
                            end=iso(b),
                            raw=len(month),
                            positive=len(month & keys["prior_only"]),
                            both=len(month & keys[BASE]),
                            chosen=len(month & chosen),
                            possible=len(month & chosen & bank[arm].keys()),
                            fills=len(actual),
                            added=len(actual - base.keys()),
                            lost=len((base.keys() & month) - actual),
                            net_by_signal=fsum(x["net"] for x in group),
                            added_net=fsum(x["net"] for x in group if x["new"]),
                        )
                    )
                flow = tables["flow"][-len(bounds) :]
                same(row["plans"], sum(x["chosen"] for x in flow))
                same(row["n"], sum(x["fills"] for x in flow))
                same(row["net"], fsum(x["net_by_signal"] for x in flow))
    for k, v in tables.items():
        export(out / (k + ".csv"), v)
    print(
        name,
        len(flags),
        len(tables["gates"]),
        sum(x["passed"] for x in tables["gates"]),
        len(tables["orders"]),
        flush=True,
    )


def audit(root, prefix, run, dest, expected=None):
    manifest()
    dest.mkdir()
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=4) as workers:
        jobs = [
            workers.submit(
                panel, root, prefix, run / name, name, src, prior, out, origins, folder
            )
            for name, src, prior, out, origins, folder in panels(
                root / "prior" / "inputs", dest, Path(tmp)
            )
        ]
        for job in jobs:
            job.result()
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
