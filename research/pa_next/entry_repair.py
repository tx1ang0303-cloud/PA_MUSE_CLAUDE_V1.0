"""Only repair infeasible four-hour quote amounts from fully matched one-minute bars."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from archive import LIMITS
from entry_sources import BEGIN, END, chunk, digest, population, verify
from verify_minute import require


def invalid(a):
    return np.flatnonzero(
        (a[:, 7] < a[:, 3] * a[:, 6] * (1 - 1e-5) - 1e-6)
        | (a[:, 7] > a[:, 2] * a[:, 6] * (1 + 1e-5) + 1e-6)
    )


def corrected(row, raw, face):
    t = int(row[0])
    z = verify(raw, 60, t, t + 14400, face)
    real = z[z[:, 5] > 0]
    if not len(real):
        raise ValueError("no trades")
    values = [
        real[0, 1],
        real[:, 2].max(),
        real[:, 3].min(),
        real[-1, 4],
        raw[:, 5].sum(),
        raw[:, 6].sum(),
    ]
    if not np.allclose(row[1:7], values, rtol=1e-10, atol=1e-10):
        raise ValueError("inconsistent terms")
    return float(z[:, 5].sum())


def fix(s, a, folder, face, report):
    for i in invalid(a):
        t = int(a[i, 0])
        file = chunk(folder, s, t, t + 14400, 60, True)
        require(report[file.name] == digest(file))
        a[i, 7] = corrected(a[i], np.load(file), face)
    return a


def collect(src, base, folder):
    folder.mkdir(exist_ok=True)
    requests = []
    LIMITS["www.okx.com"] = 0.15
    for s, (face, held) in population(src).items():
        file = chunk(base, s, BEGIN, END, 14400, True)
        a = np.load(file)
        for i in invalid(a):
            requests.append((s, int(a[i, 0])))

    def job(task):
        s, t = task
        path = chunk(folder, s, t, t + 14400, 60, False)
        return path.name, digest(path)

    print("to verify", len(requests), flush=True)
    with ThreadPoolExecutor(6) as pool:
        checks = dict(pool.map(job, requests))
    (folder / "hashes.json").write_text(json.dumps(checks, sort_keys=True))


if __name__ == "__main__":
    import sys

    from entry_sources import frames

    src, base, folder = map(Path, sys.argv[1:])
    collect(src, base, folder)
    data, info = frames(src, base, folder)
    print(len(data), [r for r in info if r.get("excluded")])
