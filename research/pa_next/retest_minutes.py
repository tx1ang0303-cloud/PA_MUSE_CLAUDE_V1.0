"""Map each eligible setup to public monthly minutes. Local paths never enter exports."""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np

from archive import LIMITS, TZ, fetch_one, inventory
from compare import loadcsv
from entry_sources import digest
from retest_source import COINS, STOCKS
from verify_minute import require


def ranges(inputs):
    wanted = defaultdict(set)
    for r in loadcsv(inputs / "signals.csv"):
        if not int(r["coverage"]):
            continue
        s = r["symbol"]
        t = int(r["end"])
        left = t - 900
        right = min(
            t + 74 * 3600, int(r["exit_by"]) + 900 if r["exit_by"] else t + 74 * 3600
        )
        for x in [left, right - 1]:
            wanted[datetime.fromtimestamp(x, TZ).strftime("%Y-%m")].add(s)
    return wanted


def name(s, m):
    return f"{s}-USDT-SWAP-candlesticks-{m}.zip"


def gather(inputs, raw, folders):
    LIMITS["www.okx.com"] = 0.52
    wanted = ranges(inputs)
    paths = {}
    todo = defaultdict(set)
    for m, syms in wanted.items():
        for s in sorted(syms):
            n = name(s, m)
            for dr in [raw, *folders]:
                p = dr / n
                if p.is_file():
                    paths[n] = str(p)
                    break
            else:
                todo[m].add(s)
    print(
        "months",
        sum(map(len, wanted.values())),
        "local",
        len(paths),
        "needed",
        sum(map(len, todo.values())),
        flush=True,
    )
    windows = []
    dates = [
        f"{year}-{month:02d}" for year in range(2022, 2027) for month in range(1, 13)
    ]
    for j in range(0, len(dates), 4):
        names = sorted(set().union(*(todo[m] for m in dates[j : j + 4])))
        for i in range(0, len(names), 5):
            windows.append(
                (
                    names[i : i + 5],
                    dates[j] + "-01",
                    min(
                        dates[j + 4] + "-01" if j + 4 < len(dates) else "2026-12-01",
                        "2026-12-01",
                    ),
                )
            )

    def links(a):
        return dict(inventory(*a, 2))

    with ThreadPoolExecutor(6) as pool:
        index = {k: v for r in pool.map(links, windows) for k, v in r.items()}
    want = sorted(name(s, m) for m, items in todo.items() for s in items)
    require(all(n in index for n in want))
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(fetch_one, raw, (k, index[k])) for k in want]
        for i, e in enumerate(as_completed(jobs)):
            n, h = e.result()
            if len(h) != 64:
                raise ValueError("cannot read " + n)
            paths[n] = str(raw / n)
            if i % 75 == 0:
                print(i + 1, "of", len(want), flush=True)
    (raw / "local.json").write_text(json.dumps(paths, sort_keys=True))


def load_minutes(p, s):
    import zipfile

    import pandas as pd

    with zipfile.ZipFile(p) as z:
        require(len(z.infolist()) == 1 and z.infolist()[0].file_size <= 20000000)
        with z.open(z.namelist()[0]) as stream:
            data = pd.read_csv(stream, float_precision="round_trip")
    require((data.instrument_name == s + "-USDT-SWAP").all())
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
    valid = (
        np.isfinite(a[:, :7]).all(axis=1)
        & (t % 60000 == 0)
        & (flag == 1)
        & (l > 0)
        & (l <= np.minimum(o, c))
        & (np.maximum(o, c) <= h)
        & (v >= 0)
    )
    t /= 1000
    return a[valid], int((~valid).sum())


def extract(args):
    s, specs, paths, spans, raw = args
    hashes = {}
    blocks = []
    unit = float(specs[s]["ctVal"])
    for n in sorted(k for k in paths if k.startswith(s + "-")):
        p = Path(paths[n])
        hashes[n] = digest(p)
        z, invalid = load_minutes(p, s)
        if invalid:
            hashes["malformed_" + n] = invalid
        mask = np.isnan(z[:, 8])
        # Historical vol_ccy can be rounded. Compare quote turnover directly
        # to the OHLC bounds times contract count and face instead.
        mismatch = ~np.isclose(z[:, 7], unit * z[:, 5], rtol=1e-7, atol=1e-12) & ~mask
        if mismatch.any():
            hashes["base_discrepancies_" + n] = int(mismatch.sum())
        x = z[:, :6].copy()
        x[:, 5] = np.where(mask, z[:, 3] * z[:, 5] * unit, z[:, 8])
        if mask.any():
            hashes["lower_bound_" + n] = int(mask.sum())
        bad = (x[:, 5] < z[:, 3] * z[:, 5] * unit * (1 - 1e-5) - 1e-6) | (
            x[:, 5] > z[:, 2] * z[:, 5] * unit * (1 + 1e-5) + 1e-6
        )
        if bad.any():
            hashes["invalid_quote_" + n] = int(bad.sum())
        x = x[~bad]
        require(np.isfinite(x).all() and (x[:, 5] >= 0).all())
        blocks.append(x)
    result = {}
    if blocks:
        a = np.concatenate(blocks)
        # Monthly export may contain out-of-order records and duplicates.
        # Require one observation per requested minute, reconciling conflicts separately.
        a = a[np.argsort(a[:, 0], kind="stable")]
        for (n, sym), windows in spans.items():
            if s != sym:
                continue
            stamps = np.unique(
                np.concatenate([np.arange(begin, end, 60) for begin, end in windows])
            )
            i, j = (
                np.searchsorted(a[:, 0], stamps),
                np.searchsorted(a[:, 0], stamps, side="right"),
            )
            x = a[np.minimum(i, len(a) - 1)].copy()
            missing = j == i
            equal = 0
            for k in np.flatnonzero(j - i > 1):
                if np.all(a[i[k] : j[k]] == x[k]):
                    equal += 1
                else:
                    missing[k] = True
            if equal:
                hashes["identical_" + n + "_" + s] = int(equal)
            x[missing, 0] = stamps[missing]
            x[missing, 1:] = np.nan
            result[n + "_" + s] = x
    np.savez(raw / (s + ".npz"), **result)
    return hashes


def compact(inputs, raw, *, symbols=None):
    universe = COINS + STOCKS if symbols is None else symbols
    specs = json.loads((inputs / "specs.json").read_text())
    paths = json.loads((raw / "local.json").read_text())
    spans = defaultdict(list)
    for r in loadcsv(inputs / "signals.csv"):
        if not int(r["coverage"]):
            continue
        t = int(r["end"])
        cut = min(
            t + 74 * 3600, int(r["exit_by"]) + 900 if r["exit_by"] else t + 74 * 3600
        )
        spans[r["period"], r["symbol"]].append((t - 900, cut))
    from concurrent.futures import ProcessPoolExecutor

    from entry_sources import verify
    from retest_source import candles

    jobs = [(s, specs, paths, spans, raw) for s in universe]
    result = {}
    hashes = {}
    require(
        set(paths)
        == {name(s, m) for m, symbols in ranges(inputs).items() for s in symbols}
    )
    # Always rebuild the slices: the specs and event windows can change
    # without changing a single monthly source archive.
    with ProcessPoolExecutor(6) as pool:
        for i, v in enumerate(pool.map(extract, jobs)):
            hashes.update(v)
            print("instrument", i + 1, len(hashes), flush=True)
    require(all(digest(Path(v)) == hashes[k] for k, v in paths.items()))
    for s in universe:
        with np.load(raw / (s + ".npz")) as z:
            for k in z.files:
                x = z[k]
                indexes = np.flatnonzero(np.isnan(x[:, 1]))
                if len(indexes):
                    print("reconcile", k, len(indexes), flush=True)
                    for block in np.split(
                        indexes, np.flatnonzero(np.diff(x[indexes, 0]) != 60) + 1
                    ):
                        first, last = int(x[block[0], 0]), int(x[block[-1], 0]) + 60
                        if s in COINS + STOCKS:
                            more = candles(raw, s, first, last, 60)
                            x[block] = verify(
                                more, 60, first, last, float(specs[s]["ctVal"])
                            )
                            tag = f"{s}_60_{first}_{last}.npy"
                        else:
                            from path_sources import api

                            x[block], file = api(
                                raw, s, first, last, float(specs[s]["ctVal"])
                            )
                            tag = file.name
                        hashes[tag] = digest(raw / tag)
                expected = np.unique(
                    np.concatenate(
                        [np.arange(a, b, 60) for a, b in spans[tuple(k.split("_"))]]
                    )
                )
                require(np.isfinite(x).all() and np.array_equal(x[:, 0], expected))
                result[k] = x
    with np.load(inputs / "rates.npz") as z:
        for k in list(result):
            result[k + "_rates"] = z[k + "_rates"]
    print(
        "windows",
        len(spans),
        "rows",
        sum(len(a) for k, a in result.items() if not k.endswith("_rates")),
        len(hashes),
        flush=True,
    )
    np.savez_compressed(inputs / "minutes.npz", **result)
    (inputs / "candles.json").write_text(json.dumps(hashes, sort_keys=True))


if __name__ == "__main__":
    import sys

    mode, *args = sys.argv[1:]
    folder, raw, *extra = map(Path, args)
    if mode == "get":
        gather(folder, raw, extra)
    elif mode == "read":
        compact(folder, raw)
    else:
        raise ValueError("unknown action")
