"""Two fixed panels. Public archives only. Incomplete calendars are excluded."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from boost92_data import read
from compare import export
from pause95_data import SYMS as SECOND
from sync102_data import SYMS as THIRD
from trend70_data import day
from trend91_fetch import SYMS as FIRST
from trend91_fetch import fetch
from trend91_fetch import tasks as base_archives
from verify_minute import require

COHORT = {"prior20": FIRST + SECOND, "third24": THIRD}
CONFIG = {
    "prior20": ("2020-08", "2020-12", "2021-01-01", 153),
    "third24": ("2023-12", "2024-12", "2025-01-01", 397),
}


def tasks(name):
    lo, hi, _, _ = CONFIG[name]
    for year in range(int(lo[:4]), int(hi[:4]) + 1):
        for row in base_archives():
            if row[0] != "BTC":
                continue
            month = row[1].replace("2021", str(year))
            if lo <= month <= hi:
                for s in COHORT[name]:
                    yield tuple(x.replace("BTC", s).replace(row[1], month) for x in row)


def acquire(name, folder):
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        n = 0
        for i, ok in enumerate(
            pool.map(lambda row: fetch(folder, row), tasks(name)), 1
        ):
            n += int(ok)
            if i % 48 == 0:
                print(i, n, flush=True)


def build(name, folder, dest):
    dest.mkdir()
    daily = {}
    panel = {}
    rows = []
    result = []
    for s in COHORT[name]:
        parts = {"k": [], "f": []}
        errors = []
        for row in tasks(name):
            if row[0] != s:
                continue
            try:
                a, info = read(folder, row, daily)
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
        require(np.all(np.diff(a[:, 0]) == 900) and np.all(np.diff(f[:, 0]) == 28800))
        panel[s] = a[a[:, 0] < day(CONFIG[name][2])]
        panel[s + "_rates"] = f[f[:, 0] < day(CONFIG[name][2])]
    export(dest / "manifest.csv", rows)
    export(dest / "coverage.csv", result)
    print("included", len(panel) // 2, flush=True)
    require(len(panel) >= 24)
    np.savez_compressed(dest / "panel.npz", **panel)


def load(folder):
    name = folder.name
    with np.load(folder / "panel.npz", allow_pickle=False) as z:
        data = {s: (z[s], z[s + "_rates"]) for s in COHORT[name] if s in z}
    require(len(data) >= 12)
    for a, f in data.values():
        require(
            len(f) == CONFIG[name][3] * 3 - 1
            and len(a) == CONFIG[name][3] * 96 - 32
            and f[0, 0] == a[0, 0]
            and f[-1, 0] >= a[-1, 0] - 28800
            and np.all(np.diff(f[:, 0]) == 28800)
            and a[-1, 0] + 900 == day(CONFIG[name][2])
        )
    return data


if __name__ == "__main__":
    if sys.argv[1] == "--fetch":
        acquire(sys.argv[2], Path(sys.argv[3]))
    else:
        build(sys.argv[1], *map(Path, sys.argv[2:]))
