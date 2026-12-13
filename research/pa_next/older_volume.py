"""Conditional proxy for missing pre-August 2023 quote volume. Never patch prices."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from archive import utc
from compare import export
from edge_archive import read_month
from older_archive import BOUND
from probe_funding import on_minute
from verify_minute import require

SWITCH = utc("2023-08-21") // 1000


def volume(raw, face):
    missing = raw[:, 0] < SWITCH
    v, base, quote = raw[:, 5], raw[:, 7], raw[:, 8]
    if (
        not np.isfinite(face)
        or face <= 0
        or not np.array_equal(np.isnan(quote), missing)
        or not np.array_equal(np.isnan(base), missing)
    ):
        raise ValueError("quote_schema")
    if not np.allclose(base[~missing], face * v[~missing], rtol=1e-7, atol=1e-12):
        raise ValueError("face")
    low = v * face * raw[:, 3]
    val = np.where(missing, low, quote)
    if not np.isfinite(val).all() or np.any(val < 0) or np.any((v > 0) != (val > 0)):
        raise ValueError("turnover")
    bars = raw[:, :6].copy()
    bars[:, 5] = val
    return (
        bars,
        int(missing.sum()),
        float(low[~missing].sum()),
        float(val[~missing].sum()),
    )


def month(job):
    s, ym, cp, fp, face, dest = job
    a = utc(ym + "-01") // 1000
    b = next(t for t in BOUND if t > a)
    row = {
        "symbol": s,
        "month": ym,
        "candle": sha256(cp.read_bytes()).hexdigest(),
        "funding": sha256(fp.read_bytes()).hexdigest(),
        "status": "ok",
        "bars": 0,
        "rates": 0,
        "offsets": 0,
        "max_seconds": 0,
        "proxy": 0,
        "low_check": 0.0,
        "actual_check": 0.0,
    }
    try:
        raw = read_month(cp, row["candle"], s, "candlesticks")
        if not np.array_equal(raw[:, 0], np.arange(a, b, 60)):
            raise ValueError("minute_coverage")
        bars, n, lo, exact = volume(raw, face)
        pay, lag = on_minute(pd.read_csv(fp, float_precision="round_trip"), s, a, b)
    except ValueError as err:
        row["status"] = str(err).split(" candles")[0][:45]
        return row
    row.update(
        bars=len(bars),
        rates=len(pay),
        offsets=int(np.count_nonzero(lag)),
        max_seconds=int(lag.max()),
        status="aligned" if lag.any() else "ok",
        proxy=n,
        low_check=lo,
        actual_check=exact,
    )
    prefix = dest / (s + "_" + ym)
    np.save(str(prefix) + ".npy", bars)
    np.save(str(prefix) + "_fees.npy", pay)
    np.save(str(prefix) + "_offsets.npy", lag)
    return row


def build(cache, specs, dest):
    data = json.loads(cache.read_text(encoding="utf8"))
    meta = json.loads(specs.read_text())
    dest.mkdir()
    jobs = []
    for key in sorted(data):
        ym = key[-11:-4]
        if "-candlesticks-" not in key or not "2022-01" <= ym <= "2024-08":
            continue
        fund = key.replace("-candlesticks-", "-fundingrates-")
        s = key.split("-USDT-SWAP-")[0]
        if fund not in data or s not in meta or meta[s]["market"] != "crypto":
            continue
        a, b = Path(data[key]), Path(data[fund])
        require(a.name == key and b.name == fund)
        jobs.append((s, ym, a, b, float(meta[s]["ctVal"]), dest))
    with ProcessPoolExecutor(5) as workers:
        rows = []
        for x in workers.map(month, jobs, chunksize=3):
            rows.append(x)
            if len(rows) % 250 == 0:
                print(len(rows), len(jobs), flush=True)
    export(dest / "provenance.csv", rows)
    good = {r["symbol"] for r in rows if r["status"] in ("ok", "aligned")}
    (dest / "eligible.json").write_text(
        json.dumps({s: meta[s] for s in sorted(good)}, sort_keys=True)
    )
    print(len(rows), len(good))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
