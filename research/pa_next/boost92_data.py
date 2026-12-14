"""Read the frozen Binance transfer challenge. ZIPs are never extracted."""

import io
import sys
import zipfile
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np

from boost92_daily import patch, supplement
from compare import export
from trend70_data import day
from trend91_fetch import SYMS, fetch
from trend91_fetch import tasks as archives
from verify_minute import require


def check(good, why):
    if not good:
        raise ValueError(why)


def decode(b, kind, month, s, daily):
    ix = int(month[5:])
    first = int(datetime(int(month[:4]), ix, 1, tzinfo=UTC).timestamp())
    end = first + monthrange(int(month[:4]), ix)[1] * 86400
    skip = int(not b[:1].isdigit())
    x = np.loadtxt(io.BytesIO(b), delimiter=",", skiprows=skip, ndmin=2)
    check(np.isfinite(x).all(), "invalid numeric")
    if kind == "k":
        x = patch(daily, s, month, x)
        require(np.isfinite(x).all())
        check(x.shape == (int((end - first) / 900), 12), "bar count")
        check(np.array_equal(x[:, 0], 1000 * np.arange(first, end, 900)), "bar grid")
        check((x[:, 6] == x[:, 0] + 899999).all(), "close time")
        a = x[:, [0, 1, 2, 3, 4, 7]]
        a[:, 0] /= 1000
        _, o, h, l, c, v = a.T
        check(
            l.min() > 0
            and (h >= np.maximum(o, c)).all()
            and (l <= np.minimum(o, c)).all()
            and v.min() >= 0,
            "ohlcv",
        )
        return a, 0
    grid = np.arange(first, end, 28800)
    if s == "SOL" and month == "2022-11":
        # Published 8h -> 4h -> 2h -> 8h schedule. First 2h record spans 4h.
        grid = (
            3600
            * np.r_[
                np.arange(first // 3600, 463340, 8),
                463340,
                463344,
                np.arange(463348, 463546, 2),
                np.arange(463552, end // 3600, 8),
            ]
        )
        check(
            x.shape == (len(grid), 3)
            and np.array_equal(
                x[:, 1],
                np.select(
                    [grid < 463340 * 3600, grid < 463348 * 3600, grid < 463552 * 3600],
                    [8, 4, 2],
                    default=8,
                ),
            ),
            "SOL funding schedule",
        )
    else:
        check(x.shape == (len(grid), 3) and (x[:, 1] == 8).all(), "funding count")
    delta = max(abs(x[:, 0] - grid * 1000))
    check(delta <= 1000, "funding grid")
    return np.column_stack((grid, x[:, 2])), int(delta)


def read(dest, row, daily):
    s, month, kind, name, url = row
    z = dest / name
    b = z.read_bytes()
    h, n = (dest / (name + ".CHECKSUM")).read_text(encoding="ascii").split()
    require(n == name and sha256(b).hexdigest() == h)
    with zipfile.ZipFile(io.BytesIO(b)) as f:
        require(
            len(f.infolist()) == 1
            and f.infolist()[0].file_size < 3000000
            and f.namelist()[0] == name[:-3] + "csv"
        )
        a, ms = decode(f.read(f.namelist()[0]), kind, month, s, daily)
    return a, {
        "s": s,
        "month": month,
        "kind": kind,
        "url": url,
        "sha256": h,
        "rows": len(a),
        "max_ms": ms,
    }


def tasks():
    for row in archives():
        if row[1] == "2021-12":
            yield row
    for row in archives():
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
    for s, (a, f) in data.items():
        require(
            len(a) == 396 * 96 - 32
            and len(f) == 396 * 3 - 1 + (75 if s == "SOL" else 0)
            and a[-1, 0] + 900 == day("2023-01-01")
        )
    return data


if __name__ == "__main__":
    if sys.argv[1] == "--fetch":
        acquire(Path(sys.argv[2]))
    else:
        build(*map(Path, sys.argv[1:]))
