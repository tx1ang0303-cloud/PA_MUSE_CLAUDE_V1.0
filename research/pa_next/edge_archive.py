"""Public monthly data only. Two discontinuous windows are never bridged."""

import argparse
import hashlib
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from archive import HERE, fetch_one, inventory, utc
from prepare import compress

SLICES = {
    "summer": ("2023-07-01", "2023-09-01", 2),
    "winter": ("2023-11-01", "2024-02-01", 3),
}
MORE = {
    "spring": ("2024-02-01", "2024-06-01", 4),
    "july": ("2024-07-01", "2024-09-01", 2),
}


def read_month(file, sha, s, kind, *, delayed_december=False):
    if hashlib.sha256(file.read_bytes()).hexdigest() != sha:
        raise ValueError("archive hash")
    with zipfile.ZipFile(file) as z:
        if len(z.infolist()) != 1 or z.infolist()[0].file_size > 20_000_000:
            raise ValueError("archive size")
        with z.open(z.namelist()[0]) as stream:
            data = pd.read_csv(stream, float_precision="round_trip")
    if not (data.instrument_name == s + "-USDT-SWAP").all():
        raise ValueError("symbol")
    if kind == "fundingrates":
        a = data[["funding_time", "funding_rate"]].to_numpy(dtype=float)
        late = a[:, 0] % 3600000 >= 60000
        if delayed_december:
            # Retain the reported settlement minute. Coverage is checked
            # separately against every eight-hour interval by entry_sources.
            exceptional = (a[:, 0] >= utc("2022-12-18T16:00:00")) & (
                a[:, 0] < utc("2022-12-19T08:00:00")
            )
            late = late & ~exceptional
        if not np.isfinite(a).all() or late.any():
            raise ValueError("settlement time")
        a[:, 0] = a[:, 0] // 60000 * 60
        return a
    a = data[
        [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "vol",
            "confirm",
            "vol_ccy",
            "vol_quote",
        ]
    ].to_numpy(dtype=float)
    t, o, h, l, c, v, flag, base, quote = a.T
    if (
        not np.isfinite(a[:, :7]).all()
        or np.any(t % 60000)
        or not (
            (flag == 1)
            & (l > 0)
            & (l <= np.minimum(o, c))
            & (h >= np.maximum(o, c))
            & (v >= 0)
        ).all()
    ):
        raise ValueError("candles " + file.name[-11:-4])
    t /= 1000
    return a


def verify(period, s, records, archive, out, unit):
    lo, hi, n = (SLICES | MORE)[period]
    first = utc(lo) // 1000
    end = utc(hi) // 1000

    def load(kind):
        paths = sorted(
            k for k in records if "-" + kind + "-" in k and lo[:7] <= k[-11:-4] < hi[:7]
        )
        if len(paths) != n:
            raise ValueError("archive inventory")
        a = np.concatenate(
            [read_month(archive / k, records[k], s, kind) for k in paths]
        )
        if np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError("overlap")
        return a

    raw = load("candlesticks")
    minutes = raw[:, :6].copy()
    vol, base, quote = raw[:, 5], raw[:, 7], raw[:, 8]
    mask = raw[:, 0] < utc("2023-08-21") // 1000
    if not np.array_equal(np.isnan(quote), mask) or not np.array_equal(
        np.isnan(base), mask
    ):
        raise ValueError("volume coverage")
    if not np.allclose(base[~mask], vol[~mask] * unit, rtol=1e-7, atol=1e-12):
        raise ValueError("contract size mismatch")
    minutes[:, 5] = np.where(mask, vol * unit * minutes[:, 3], quote)
    if (
        not np.isfinite(minutes).all()
        or np.any(minutes[:, 5] < 0)
        or np.any((minutes[:, 5] > 0) != (vol > 0))
    ):
        raise ValueError("volume")
    fees = load("fundingrates")
    if not np.array_equal(minutes[:, 0], np.arange(first, end, 60)):
        raise ValueError("minute gaps")
    if (
        fees[0, 0] < first
        or fees[-1, 0] >= end
        or np.diff(np.r_[first, fees[:, 0], end]).max() > 28800
    ):
        raise ValueError("funding gaps")
    np.save(out / period / (s + ".npy"), minutes)
    np.savez(out / period / (s + ".npz"), funding=fees, bars=compress(minutes))
    return dict(
        period=period,
        symbol=s,
        minutes=len(minutes),
        fees=len(fees),
        proxy=int(mask.sum()),
    )


def collect(archive, out, specs, *, extra=False):
    slices = MORE if extra else SLICES
    specs = json.loads(specs.read_text())
    names = json.loads((HERE / "edge_universe.json").read_text())
    archive.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    for period in slices:
        (out / period).mkdir(exist_ok=True)
    inventory_file = archive / "index.json"
    if not inventory_file.exists():
        links = {}
        for i in range(0, len(names), 5):
            for a, b, _ in slices.values():
                for module in [2, 3]:
                    links.update(inventory(names[i : i + 5], a, b, module))
        inventory_file.write_text(json.dumps(links, indent=1))
    links = json.loads(inventory_file.read_text())
    print(len(links), flush=True)
    with (
        ThreadPoolExecutor(6) as net,
        ProcessPoolExecutor(3) as cpu,
        (archive / "checks.txt").open("w") as log,
    ):
        requests = {
            s: [
                net.submit(fetch_one, archive, item)
                for item in sorted(links.items())
                if item[0].startswith(s + "-")
            ]
            for s in names
        }
        tasks = {}
        for i, s in enumerate(names):
            files = dict(t.result() for t in requests[s])
            if any(v.startswith("ERROR") for v in files.values()):
                raise ValueError("download failure " + s)
            for k, h in files.items():
                print(k, h, file=log, flush=True)
            for p in slices:
                tasks[p, s] = cpu.submit(
                    verify, p, s, files, archive, out, float(specs[s]["ctVal"])
                )
            if i % 10 == 0:
                print(i, s, flush=True)
        results = []
        for (period, s), job in tasks.items():
            try:
                results.append(job.result())
            except ValueError as e:
                results.append(dict(period=period, symbol=s, excluded=str(e)))
                print("coverage", period, s, str(e)[:72], flush=True)
    (out / "checks.json").write_text(json.dumps(results, indent=1))
    print("valid", sum("minutes" in x for x in results), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archive", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("specs", type=Path)
    cli.add_argument("--extra", action="store_true")
    a = cli.parse_args()
    collect(a.archive, a.out, a.specs, extra=a.extra)
