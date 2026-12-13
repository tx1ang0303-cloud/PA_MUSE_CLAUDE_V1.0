"""Identify archived intra-minute settlement stamps. Signals never use the rate early."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from archive import utc
from compare import export, loadcsv
from prepare import parse
from probe_archive import BOUND
from verify_minute import require


def on_minute(frame, symbol, left, right):
    if not (frame.instrument_name == symbol + "-USDT-SWAP").all():
        raise ValueError("wrong contract")
    a = frame[["funding_time", "funding_rate"]].to_numpy(dtype=float)
    if len(a) < 2 or not np.isfinite(a).all() or (a[:, 0] % 1000).any():
        raise ValueError("invalid cash flow")
    a[:, 0] /= 1000
    offsets = a[:, 0] % 3600
    if np.any(offsets >= 60):
        raise ValueError("outside first minute")
    a[:, 0] -= offsets
    if (
        a[0, 0] != left
        or a[-1, 0] >= right
        or np.diff(a[:, 0]).min() <= 0
        or np.diff(np.r_[a[:, 0], right]).max() > 28800
    ):
        raise ValueError("coverage")
    return a, offsets


def restore(row, files, src):
    r = dict(row, offsets=0, max_seconds=0)
    if row["status"] != "incomplete_fields":
        return r
    s, m = row["symbol"], row["month"]
    c = Path(files[f"{s}-USDT-SWAP-candlesticks-{m}.zip"])
    f = Path(files[f"{s}-USDT-SWAP-fundingrates-{m}.zip"])
    require(sha256(f.read_bytes()).hexdigest() == row["funding"])
    a = utc(m + "-01") // 1000
    b = next(t for t in BOUND if t > a)
    try:
        carry, offsets = on_minute(
            pd.read_csv(f, float_precision="round_trip"), s, a, b
        )
        if not offsets.any():
            return r
        price = parse(c, row["candle"], s, "candlesticks")
    except ValueError:
        return r
    if not np.array_equal(price[:, 0], np.arange(a, b, 60)):
        return r
    np.save(src / (s + "_" + m + ".npy"), price)
    np.save(src / (s + "_" + m + "_fees.npy"), carry)
    np.save(src / (s + "_" + m + "_offsets.npy"), offsets)
    return dict(
        r,
        status="aligned",
        bars=len(price),
        rates=len(carry),
        offsets=int(np.count_nonzero(offsets)),
        max_seconds=int(offsets.max()),
    )


def enrich(src, cache, specs):
    rows = loadcsv(src / "archive.csv")
    files = json.loads(cache.read_text())
    meta = json.loads(specs.read_text())
    with ThreadPoolExecutor(5) as pool:
        updated = list(pool.map(lambda r: restore(r, files, src), rows))
    names = sorted({r["symbol"] for r in updated if r["status"] in ("ok", "aligned")})
    export(src / "provenance.csv", updated)
    (src / "eligible.json").write_text(
        json.dumps({s: meta[s] for s in names}, sort_keys=True)
    )
    print(len(names), sum(x["status"] == "aligned" for x in updated), "extra months")


if __name__ == "__main__":
    enrich(*map(Path, sys.argv[1:]))
