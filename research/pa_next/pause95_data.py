"""Disjoint panel during the 2022 drawdown. No use in parameter development."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from boost92_data import read
from compare import export
from pause95_daily import SYMBOLS, repair, supplement
from trend70_data import day
from trend91_fetch import fetch
from trend91_fetch import tasks as archives
from verify_minute import require

SYMS = [
    "1INCH",
    "ALGO",
    "AXS",
    "BAND",
    "BAT",
    "CHZ",
    "EGLD",
    "GRT",
    "HBAR",
    "ICP",
    "IOST",
    "IOTA",
    "KSM",
    "MANA",
    "NEO",
    "ONT",
    "QTUM",
    "RSR",
    "SAND",
    "SNX",
    "THETA",
    "YFI",
    "ZEC",
    "ZIL",
    "ZRX",
]


def months():
    for r in archives():
        if r[0] == "BTC":
            for s in SYMS:
                yield tuple(x.replace("BTC", s) for x in r)


def tasks():
    for row in months():
        if row[1] == "2021-12":
            yield row
    for row in months():
        yield tuple(x.replace("2021-", "2022-") for x in row)


def acquire(folder):
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        n = 0
        for i, ok in enumerate(pool.map(lambda row: fetch(folder, row), tasks()), 1):
            n += int(ok)
            if i % 48 == 0:
                print(i, n, flush=True)


def build(folder, dest):
    dest.mkdir()
    daily = supplement(folder, dest)
    panel = {}
    rows = []
    result = []
    for s in SYMS:
        parts = {"k": [], "f": []}
        errors = []
        for row in tasks():
            if row[0] != s:
                continue
            try:
                reader = (
                    repair
                    if s in SYMBOLS
                    and row[1] in ("2022-02", "2022-04")
                    and row[2] == "k"
                    else read
                )
                a, info = reader(folder, row, daily)
            except (FileNotFoundError, ValueError) as e:
                errors.append(
                    row[1]
                    + row[2]
                    + " "
                    + ("missing" if isinstance(e, FileNotFoundError) else str(e))
                )
                continue
            parts[row[2]].append(a)
            rows.append(info)
        result.append({"s": s, "accepted": int(not errors), "issues": "|".join(errors)})
        if errors:
            continue
        a, f = map(np.vstack, (parts["k"], parts["f"]))
        require(
            np.all(np.diff(a[:, 0]) == 900)
            and np.isin(np.diff(f[:, 0]), [7200, 14400, 28800]).all()
        )
        panel[s] = a[a[:, 0] < day("2023-01-01")]
        panel[s + "_rates"] = f[f[:, 0] < day("2023-01-01")]
    export(dest / "manifest.csv", rows)
    export(dest / "coverage.csv", result)
    print("included", len(panel) // 2, flush=True)
    require(len(panel) >= 24)
    np.savez_compressed(dest / "panel.npz", **panel)


def load(folder):
    with np.load(folder / "panel.npz", allow_pickle=False) as z:
        data = {s: (z[s], z[s + "_rates"]) for s in SYMS if s in z}
    require(len(data) >= 12)
    for a, f in data.values():
        require(
            len(a) == 396 * 96 - 32
            and len(f) == 396 * 3 - 1
            and np.all(np.diff(f[:, 0]) == 28800)
            and a[-1, 0] + 900 == day("2023-01-01")
        )
    return data


if __name__ == "__main__":
    if sys.argv[1] == "--fetch":
        acquire(Path(sys.argv[2]))
    else:
        build(*map(Path, sys.argv[1:]))
