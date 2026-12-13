"""Build the precise Sep 13-Dec 12 PA41 extension. Dec 1 is the archived seam."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from attempt_setup import observe
from compare import export, loadcsv
from level_setup import retest
from payoff_study import ranking
from recent_inputs import END, JOIN, date, fetch, jobs, rd
from session_setup import WINDOWS, scan
from verify_minute import require
from waves import sessions

START = JOIN - 74 * 3600


def stitch(z, a, stock):
    step = 1800 if stock else 14400
    require(z[-1, 0] == JOIN and a[0, 0] == JOIN - step and a[-1, 0] == END - step)
    require(
        np.array_equal(z[-1, 1:5], a[0, 1:5])
        and np.isclose(z[-1, 5], a[0, 5], rtol=1e-4)
    )
    if stock:
        hours = sessions()
        a = a[[t in hours and hours[t][1] % 2 == 0 for t in a[:, 0]]]
        seq = [hours[t][1] // 2 for t in a[:, 0]]
        stop = [hours[t][0] for t in a[:, 0]]
    else:
        seq = a[:, 0] // 14400
        stop = np.zeros(len(a))
    x = np.column_stack((a[:, 0] + step, a[:, 1:], seq, stop))
    require(x[0, 6] == z[-1, 6] and np.all(np.diff(x[:, 6]) == 1))
    return np.vstack((z, x[1:]))


def assemble(p, raw, old):
    meta = rd(raw / "specs.json")
    prior = {}
    for g in ("inputs", "extra", "broad"):
        with np.load(p / g / "frames.npz") as f:
            for k in f.files:
                if k.startswith(("late_", "transfer_")):
                    a = f[k]
                    prior[k.split("_")[1]] = a[a[:, 0] >= date("11-15")]
    absent = set(meta) - set(prior)
    with np.load(p / "broad/ranking_inputs.npz") as f:
        for s in absent:
            a = f["2026_" + s]
            prior[s] = a[(a[:, 0] >= date("11-15")) & (a[:, 0] <= JOIN)]
    nov = set(rd(p / "inputs/specs.json")) | set(rd(p / "extra/specs.json"))
    nov.update(
        x["symbol"]
        for x in loadcsv(p / "broad/ranking.csv")
        if int(x["rank"]) <= 40 and int(x["end"]) == JOIN
    )
    frames = {}
    for s in sorted(set(meta) | nov):
        a = prior[s]
        stock = bool(a[0, 7])
        step = 1800 if stock else 14400
        if s in meta:
            b = np.load(raw / f"{s}_{step}_{JOIN - step}_{END}.npy")
            a = stitch(a, b, stock)
        frames["late_" + s] = a
    spec = rd(old / "specs.json")
    spec.update(meta)
    return (
        frames,
        {s: spec[s] for s in sorted(set(meta) | nov)},
        sorted(nov),
        sorted(meta),
    )


def scan_recent(frames, specs, nov, dec):
    old = WINDOWS["late"]
    try:
        # Include the final 74 hours for a separate end-of-sample check.
        WINDOWS["late"] = (START, END + 74 * 3600)
        rows = []
        for k in sorted(frames):
            a = frames[k]
            s = k[5:]
            stock = bool(a[0, 7])
            for r in scan(
                a, s, "stock" if stock else "crypto", float(specs[s]["tickSz"]), "late"
            ):
                t = r["end"]
                if t >= END or s not in (nov if t < JOIN else dec):
                    continue
                if t < JOIN and (
                    (stock and r["exit_by"] < JOIN)
                    or (not stock and t + 74 * 3600 <= JOIN)
                ):
                    continue
                rows.append(r)
        return sorted(rows, key=lambda r: (r["end"], r["symbol"]))
    finally:
        WINDOWS["late"] = old


def unique(values):
    a = np.vstack(values)
    b = np.unique(a, axis=0)
    require(np.all(np.diff(b[:, 0]) > 0))
    return b


def extend(p, raw, old, folder, *, read=fetch):
    folder.mkdir()
    frames, specs, nov, dec = assemble(p, raw, old)
    records = scan_recent(frames, specs, nov, dec)
    print(
        "new",
        len(records),
        len(nov),
        len(dec),
        sum(r["market"] == "stock" for r in records),
        sum(r["end"] + 74 * 3600 > END for r in records),
        flush=True,
    )
    np.savez_compressed(folder / "frames.npz", **frames)
    for name, j in [("specs", specs), ("eligible", [nov, dec])]:
        (folder / (name + ".json")).write_text(json.dumps(j, sort_keys=True))
    export(folder / "signals.csv", records)

    def inspect(r):
        s = r["symbol"]
        plan = ranking(
            {k: str(x) if x is not None else "" for k, x in r.items()}, "floor"
        )
        t = plan.end
        lo = t - 900
        hi = min(END, t + 7200)
        a = read(s, 60, lo, hi, specs[s], raw)
        tick = float(specs[s]["tickSz"])
        cut = min(t + 74 * 3600, plan.exit_by + 900 if plan.exit_by else END, END)
        idx = frames["late_" + s][:, 0].searchsorted(t)
        close = frames["late_" + s][idx, 4]
        q = [x for x in observe(plan, a[15:120], tick, owner="system") if x["score"]]
        pb = retest(plan, r["edge"], close, a[15:120], tick, owner="system")
        if pb and pb["wide"] and pb["score"]:
            q.append(pb)
        if q:
            x = [a]
            for z in range(hi, cut, 300 * 60):
                x.append(read(s, 60, z, min(cut, z + 300 * 60), specs[s], raw))
            a = np.vstack(x)
        return s, a, bool(q)

    checked = jobs(records, folder, inspect)
    chunks = defaultdict(list)
    need = set()
    for s, a, c in checked:
        chunks[s].append(a)
        if c:
            need.add(s)
    print("potential", len(need), flush=True)

    def rates(s):
        return read(s, 0, date("11-26"), END, specs[s], raw)

    funding = dict(zip(sorted(need), jobs(sorted(need), folder, rates), strict=True))
    data = {}
    for s, z in sorted(chunks.items()):
        data["late_" + s] = unique(z)
        data["late_" + s + "_rates"] = funding.get(s, np.empty((0, 2)))
    np.savez_compressed(folder / "minutes.npz", **data)
    hashes = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(raw.glob("*.npy"))
    }
    (folder / "hashes.json").write_text(json.dumps(hashes, sort_keys=True))
    print("hashes", len(hashes), flush=True)


if __name__ == "__main__":
    extend(*map(Path, sys.argv[1:]))
