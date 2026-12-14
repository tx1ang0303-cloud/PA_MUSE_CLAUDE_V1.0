"""Next chronological transfer panel. No use in parameter development."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from boost92_data import read
from compare import export
from pause95_data import SYMS
from pause95_data import months as archives
from trend70_data import day
from trend91_fetch import fetch
from verify_minute import require


def tasks():
    for row in archives():
        if row[1] == "2021-12":
            yield tuple(x.replace("2021-", "2023-") for x in row)
    for row in archives():
        yield tuple(x.replace("2021-", "2024-") for x in row)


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
    daily = {}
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
        require(
            np.all(np.diff(a[:, 0]) == 900)
            and np.isin(np.diff(f[:, 0]), [7200, 14400, 28800]).all()
        )
        panel[s] = a[a[:, 0] < day("2025-01-01")]
        panel[s + "_rates"] = f[f[:, 0] < day("2025-01-01")]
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
            len(a) == 397 * 96 - 32
            and f[0, 0] == a[0, 0]
            and f[-1, 0] == day("2025-01-01") - 28800
            and np.isin(np.diff(f[:, 0]), [7200, 14400, 28800]).all()
            and a[-1, 0] + 900 == day("2025-01-01")
        )
    return data


if __name__ == "__main__":
    if sys.argv[1] == "--fetch":
        acquire(Path(sys.argv[2]))
    else:
        build(*map(Path, sys.argv[1:]))
