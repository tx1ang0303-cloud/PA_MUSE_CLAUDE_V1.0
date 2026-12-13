import collections
import json
from pathlib import Path

import numpy as np

from archive import utc
from compare import export
from edge_archive import read_month
from entry_sources import digest, verify
from retest import signals
from retest_source import COINS, DATES, STOCKS, candles
from verify_minute import require


def join_base(prev, raw, bridge, out):
    frames = {}
    rates = {}
    meta = json.loads((prev / "inputs/specs.json").read_text())

    def monthly(s, folder, date):
        files = sorted(folder.glob(s + "-USDT-SWAP-fundingrates-" + date + "*.zip"))
        return np.concatenate(
            [read_month(p, digest(p), s, "fundingrates") for p in files]
        )

    def four(s, a, b):
        x = candles(raw, s, a, b, 14400)
        y = verify(x, 14400, a, b, float(meta[s]["ctVal"]))
        y[:, 0] += 14400
        return np.column_stack([y, y[:, 0] // 14400 - 1, np.zeros(len(y))])

    for s in COINS:
        k = "new_" + s
        frames[k] = four(s, utc("2022-01-01") // 1000, DATES["new"][1])
        f = monthly(s, raw, "2022")
        grid = np.arange(utc("2022-01-17") // 1000, DATES["new"][1], 28800)
        grid = grid[
            (grid < utc("2022-02-22T16:00") // 1000)
            | (grid >= utc("2022-02-26") // 1000)
        ]
        require(np.isin(grid, f[:, 0]).all())
        rates[k + "_rates"] = f
    for n, v, label in (
        ("past", "earlier", "historic"),
        ("middle", "bridge", "bridge"),
    ):
        with (
            np.load(prev / v / "frames.npz") as a,
            np.load(prev / v / "minutes.npz") as m,
        ):
            for s in COINS:
                tag = label + "_" + s
                frames[n + "_" + s] = a[tag]
                if tag + "_rates" in m:
                    f = m[tag + "_rates"]
                else:
                    require(n == "middle" and s == "BTC")
                    f = monthly(s, bridge, "")
                rates[n + "_" + s + "_rates"] = f
    with (
        np.load(prev / "inputs/frames.npz") as a,
        np.load(prev / "inputs/minutes.npz") as m,
    ):
        for s in COINS + STOCKS:
            k = "late_" + s
            if s in COINS:
                july = (
                    a["july_" + s][:186]
                    if s != "ETH"
                    else four(s, utc("2024-07-01") // 1000, utc("2024-08-01") // 1000)
                )
                frames[k] = np.concatenate(
                    [july] + [a[str(y) + "_" + s] for y in (2024, 2025, 2026)]
                )
                f = np.concatenate(
                    [monthly(s, raw, "2024")]
                    + [m[str(y) + "_" + s + "_rates"] for y in (2024, 2025, 2026)]
                )
            else:
                frames[k] = a["2026_" + s]
                f = (
                    m["2026_" + s + "_rates"]
                    if "2026_" + s + "_rates" in m
                    else monthly(s, raw, "2026")
                )
            require(
                np.diff(f[:, 0]).max() <= 28800 and f[-1, 0] + 28800 >= DATES["late"][1]
            )
            rates[k + "_rates"] = f
    for k, f in frames.items():
        require(
            np.isfinite(f).all()
            and (np.diff(f[:, 0]) > 0).all()
            and (np.diff(f[:, 6]) > 0).all()
        )
        z = rates[k + "_rates"]
        require(np.isfinite(z).all() and (np.diff(z[:, 0]) > 0).all())
    out.mkdir()
    (out / "specs.json").write_text(
        json.dumps({s: meta[s] for s in COINS + STOCKS}, sort_keys=True)
    )
    np.savez_compressed(out / "frames.npz", **frames)
    np.savez_compressed(out / "rates.npz", **rates)
    rows = []
    for n in DATES:
        t = signals(out, n)
        print(
            n,
            len(t),
            collections.Counter((r["market"], r["family"], r["coverage"]) for r in t),
        )
        rows.extend(t)
    export(out / "signals.csv", rows)


if __name__ == "__main__":
    import sys

    join_base(*map(Path, sys.argv[1:]))
