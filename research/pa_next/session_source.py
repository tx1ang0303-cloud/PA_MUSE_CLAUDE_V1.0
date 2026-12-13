"""Construct session inputs from PA35 and older public snapshots, without reading trading outcomes."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from archive import utc
from compare import export, loadcsv
from entry_sources import digest
from retest_minutes import compact, gather, name, ranges
from retest_source import COINS, STOCKS
from session_setup import WINDOWS, signals
from verify_minute import require


def selection(f):
    ranks = []
    for k in sorted(f.files):
        if not k.startswith("2026_"):
            continue
        s = k[5:]
        if s in COINS + STOCKS:
            continue
        x = f[k]
        m = x[
            (x[:, 0] > utc("2026-05-01") // 1000) & (x[:, 0] <= WINDOWS["transfer"][0])
        ]
        if len(m) < 100 or min(m[:, 5]) <= 0 or not (np.diff(m[:, 6]) == 1).all():
            continue
        ranks.append(
            (
                "stock" if m[0, 7] > 0 else "crypto",
                float(m[:, 5].sum()),
                s,
                len(m),
                int(m[-1, 0]),
            )
        )
    counts = Counter()
    for g, total, s, size, at in sorted(ranks, key=lambda y: (y[0], -y[1], y[2])):
        counts[g] += 1
        yield dict(
            market=g,
            symbol=s,
            amount=total,
            bars=size,
            last=at,
            rank=counts[g],
            taken=int(counts[g] <= 10),
        )


def make(origin, archive, target):
    target.mkdir()
    meta = json.loads((origin / "specs.json").read_text())
    other = json.loads((archive / "specs.json").read_text())
    with np.load(origin / "frames.npz") as f:
        frames = dict(f)
    with np.load(origin / "rates.npz") as r:
        rates = dict(r)
    with np.load(archive / "frames.npz") as f, np.load(archive / "minutes.npz") as r:
        ranks = list(selection(f))
        export(target / "rank.csv", ranks)
        start, end = WINDOWS["transfer"]
        for item in ranks:
            if item["taken"]:
                s = item["symbol"]
                meta[s] = other[s]
                key = "transfer_" + s
                x = f["2026_" + s]
                frames[key] = x[(x[:, 0] > start - 9 * 86400) & (x[:, 0] <= end)]
                y = r["2026_" + s + "_rates"]
                y = y[(y[:, 0] >= start - 86400) & (y[:, 0] < end)]
                require(
                    y[0, 0] < start
                    and np.diff(y[:, 0]).max() <= 28800
                    and y[-1, 0] + 28800 >= end
                )
                rates[key + "_rates"] = y
    require(len(meta) == len(COINS + STOCKS) + 20)
    (target / "specs.json").write_text(json.dumps(meta, sort_keys=True))
    (target / "origins.json").write_text(
        json.dumps(
            {
                tag + "/" + f: digest(root / f)
                for root, tag, nam in [
                    (origin, "PA35", "rates.npz"),
                    (archive, "PA34", "minutes.npz"),
                ]
                for f in ["specs.json", "frames.npz", nam]
            },
            sort_keys=True,
        )
    )
    np.savez_compressed(target / "frames.npz", **frames)
    np.savez_compressed(target / "rates.npz", **rates)
    rows = signals(target)
    print(
        "signals",
        len(rows),
        Counter((r["period"], r["market"], r["family"]) for r in rows),
        flush=True,
    )
    export(target / "signals.csv", rows)


def obtain(inputs, raw, cache):
    raw.mkdir(exist_ok=True)
    names = {name(s, m) for m, syms in ranges(inputs).items() for s in syms}
    folders = sorted(
        set(
            p.parent
            for p in cache.rglob("*-USDT-SWAP-candlesticks-*.zip")
            if p.name in names
        )
    )
    gather(inputs, raw, folders)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "read":
        a, b = map(Path, args)
        compact(a, b, symbols=sorted({r["symbol"] for r in loadcsv(a / "signals.csv")}))
    else:
        {"get": obtain, "make": make}[cmd](*map(Path, args))
