"""Collect 2021 history for PA95's second cohort by the same PA91 archive checks."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from compare import export
from pause95_data import SYMS, months
from trend70_data import day
from trend91_data import read
from trend91_fetch import fetch
from verify_minute import require


def acquire(folder):
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        count = 0
        for j, ok in enumerate(pool.map(lambda row: fetch(folder, row), months()), 1):
            count += int(ok)
            if j % 50 == 0:
                print(j, count, flush=True)
    print("verified", count, flush=True)


def build(folder, dest):
    dest.mkdir()
    panel = {}
    rows = []
    result = []
    for s in SYMS:
        parts = {"k": [], "f": []}
        errors = []
        for row in months():
            if row[0] != s:
                continue
            try:
                a, info = read(folder, row)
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
        panel[s] = a[a[:, 0] < day("2022-01-01")]
        panel[s + "_rates"] = f[f[:, 0] < day("2022-01-01")]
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
            len(a) == 365 * 96 - 32
            and len(f) == 365 * 3 - 1
            and a[-1, 0] + 900 == day("2022-01-01")
        )
    return data


if __name__ == "__main__":
    if len(sys.argv) == 2:
        acquire(Path(sys.argv[1]))
    else:
        build(*map(Path, sys.argv[1:]))
