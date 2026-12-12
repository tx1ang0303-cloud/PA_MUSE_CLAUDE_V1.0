"""Strict import of public 2026 monthly archives. No interpolation or order API."""

import argparse
import hashlib
import io
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from archive import HERE, utc


def universe():
    pools = json.loads((HERE / "pools.json").read_text())
    data = {
        s: (pool, m)
        for pool, sides in pools.items()
        for m, syms in sides.items()
        for s in syms
    }
    if len(data) != 84:
        raise ValueError("pool mismatch")
    return data


def parse(path, sha, sym, kind):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(path.name)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if len(z.infolist()) != 1 or z.infolist()[0].file_size > 20_000_000:
            raise ValueError("unexpected archive")
        with z.open(z.namelist()[0]) as f:
            cols = (
                ["open_time", "open", "high", "low", "close", "vol_quote", "confirm"]
                if kind == "candlesticks"
                else ["funding_time", "funding_rate"]
            )
            df = pd.read_csv(
                f, usecols=["instrument_name"] + cols, float_precision="round_trip"
            )
    if not (df["instrument_name"] == sym + "-USDT-SWAP").all():
        raise ValueError("unexpected instrument")
    a = df[cols].to_numpy(dtype=float)
    if not np.isfinite(a).all() or (a[:, 0] % 60000).any():
        raise ValueError("bad input")
    if kind == "candlesticks":
        t, o, h, l, c, v, flag = a.T
        if not (
            (flag == 1)
            & (v >= 0)
            & (h >= np.maximum(o, c))
            & (l <= np.minimum(o, c))
            & (l > 0)
        ).all():
            raise ValueError("OHLC " + path.name)
        a = a[:, :6]
    a[:, 0] /= 1000
    return a


def compress(a):
    start = np.flatnonzero(a[:, 0] % 900 == 0)
    start = start[start + 14 < len(a)]
    start = start[a[start + 14, 0] == a[start, 0] + 840]
    b = a[start[:, None] + np.arange(15)]
    return aggregate(b)


def aggregate(b):
    # Empty leading minutes carry a stale last price. Do not count these as trades.
    real = b[:, :, 5] > 0
    real[~real.any(axis=1), 0] = True
    ii = np.arange(len(b))
    return np.column_stack(
        [
            b[:, 0, 0],
            b[ii, real.argmax(1), 1],
            np.where(real, b[:, :, 2], -np.inf).max(1),
            np.where(real, b[:, :, 3], np.inf).min(1),
            b[ii, -1 - real[:, ::-1].argmax(1), 4],
            b[:, :, 5].sum(1),
        ]
    )


def process(sym, src, out, checks):
    def batch(typ):
        files = sorted(src.glob(sym + "-USDT-SWAP-" + typ + "-*.zip"))
        a = np.concatenate([parse(f, checks[f.name], sym, typ) for f in files])
        if not len(a) or (np.diff(a[:, 0]) <= 0).any():
            raise ValueError("bad order " + sym)
        return a, [p.name[-11:-4] for p in files]

    a, months = batch("candlesticks")
    f, carry = batch("fundingrates")
    if months != carry or months != [
        f"2026-{i:02}" for i in range(int(months[0][-2:]), 12)
    ]:
        raise ValueError("funding coverage " + sym)
    gaps = np.diff(a[:, 0])
    if (
        f[0, 0] - a[0, 0] > 28800
        or a[-1, 0] - f[-1, 0] > 28800
        or np.diff(f[:, 0]).max() > 28800
    ):
        raise ValueError("funding gap " + sym)
    b = compress(a)
    np.save(out / (sym + ".npy"), a)
    np.savez(out / (sym + ".npz"), bars=b, funding=f)
    return dict(
        symbol=sym,
        first=int(a[0, 0]),
        last=int(a[-1, 0]),
        minutes=len(a),
        zero=int((a[:, 5] == 0).sum()),
        gaps=int((gaps != 60).sum()),
        lost=int((gaps // 60 - 1).sum()),
        bars=len(b),
        fees=len(f),
        max_fee_gap=int(np.diff(f[:, 0]).max()),
        coverage_end=bool(a[-1, 0] + 60 == utc("2026-12-01") // 1000),
    )


def main(src, out):
    out.mkdir(parents=True, exist_ok=True)
    checks = dict(
        line.split(" ", 1)
        for line in (src / "archive-checks.txt").read_text().splitlines()
    )
    if (
        set(checks) != set(json.loads((src / "archive-index.json").read_text()))
        or len(checks) != 1712
    ):
        raise ValueError("incomplete downloads")
    with ThreadPoolExecutor(4) as pool:
        jobs = {s: pool.submit(process, s, src, out, checks) for s in universe()}
        rows = []
        for s, r in jobs.items():
            try:
                rows.append(r.result())
            except Exception as exc:
                print(s, repr(exc), flush=True)
        if len(rows) != 84:
            raise ValueError("incomplete study")
    (out / "checks.json").write_text(json.dumps(rows, indent=1))
    print(
        len(rows),
        sum(r["minutes"] for r in rows),
        sum(r["fees"] for r in rows),
        sum(r["lost"] for r in rows),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archives", type=Path)
    p.add_argument("cache", type=Path)
    x = p.parse_args()
    main(x.archives, x.cache)
