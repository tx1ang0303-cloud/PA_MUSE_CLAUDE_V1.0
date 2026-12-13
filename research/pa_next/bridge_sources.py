"""Additional public OKX year, fixed list from the previous early study."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from archive import LIMITS, fetch_one, inventory, utc
from compare import loadcsv
from edge_archive import read_month
from entry_repair import fix, invalid
from entry_sources import chunk, digest, verify
from verify_minute import require

BEGIN, START, UNTIL, END = [
    utc(v) // 1000 for v in ("2023-06-24", "2023-07-01", "2024-06-28", "2024-07-01")
]


def members(earlier):
    m = {r["symbol"]: int(r["reserved"]) for r in loadcsv(earlier / "catalog.csv")}
    require(len(m) == 56 and sum(x == 0 for x in m.values()) == 23)
    return m


def files(earlier, raw, local):
    symbols = sorted(members(earlier))
    raw.mkdir(exist_ok=True)
    LIMITS["www.okx.com"] = 0.152
    path = raw / "index.json"
    if not path.exists() and not local:
        links = {}
        for a, b in [
            ("2023-07-01", "2023-11-01"),
            ("2023-11-01", "2024-03-01"),
            ("2024-03-01", "2024-07-01"),
        ]:
            for k in range(0, len(symbols), 5):
                links.update(inventory(symbols[k : k + 5], a, b, 3))
        path.write_text(json.dumps(links, sort_keys=True))
    links = json.loads(path.read_text())
    print("archives listed", len(links), flush=True)

    def one(item):
        name, url = item
        if local:
            return name, digest(raw / name)
        _, h = fetch_one(raw, item)
        if len(h) != 64:
            raise ValueError("funding file " + name)
        return name, h

    def four(s):
        bar = chunk(raw, s, BEGIN, END, 14400, local, bridge=True)
        return bar.name, digest(bar)

    hashes = {}
    with ThreadPoolExecutor(6) as rates, ThreadPoolExecutor(6) as candles:
        jobs = [candles.submit(four, s) for s in symbols] + [
            rates.submit(one, k) for k in sorted(links.items())
        ]
        for i, j in enumerate(as_completed(jobs)):
            k, v = j.result()
            hashes[k] = v
            if i % 150 == 0:
                print(len(hashes), len(jobs), flush=True)
    log = raw / "hashes.json"
    if log.exists() or local:
        require(json.loads(log.read_text()) == hashes)
    else:
        log.write_text(json.dumps(hashes, sort_keys=True))
    print("raw", len(hashes), flush=True)


def repairs(earlier, raw, folder, local):
    folder.mkdir(exist_ok=True)
    LIMITS["www.okx.com"] = 0.152
    jobs = []
    for s in members(earlier):
        a = np.load(chunk(raw, s, BEGIN, END, 14400, True))
        jobs.extend((s, int(a[i, 0])) for i in invalid(a))
    print("repair probes", len(jobs), flush=True)

    def check(z):
        s, t = z
        f = chunk(folder, s, t, t + 14400, 60, local, bridge=True)
        return f.name, digest(f)

    with ThreadPoolExecutor(6) as pool:
        summary = dict(pool.map(check, jobs))
    path = folder / "hashes.json"
    if local or path.exists():
        require(json.loads(path.read_text()) == summary)
    else:
        path.write_text(json.dumps(summary, sort_keys=True))


def frames(earlier, raw, folder):
    meta = json.loads((earlier / "specs.json").read_text())
    h = json.loads((raw / "hashes.json").read_text())
    patches = json.loads((folder / "hashes.json").read_text())
    data, info = {}, []
    for s, held in members(earlier).items():
        bar = chunk(raw, s, BEGIN, END, 14400, True)
        require(h[bar.name] == digest(bar))
        face = float(meta[s]["ctVal"])
        try:
            a = np.load(bar)
            count = len(invalid(a))
            z = verify(fix(s, a, folder, face, patches), 14400, BEGIN, END, face)
            names = sorted(
                k for k in h if k.startswith(s + "-") and "-fundingrates-" in k
            )
            if len(names) != 12:
                raise ValueError("month count")
            f = np.concatenate(
                [read_month(raw / n, h[n], s, "fundingrates") for n in names]
            )
            if not np.array_equal(f[:, 0], np.arange(START, END, 28800)):
                raise ValueError("funding interval")
            z[:, 0] += 14400
            b = np.column_stack([z, z[:, 0] // 14400 - 1, np.zeros(len(z))])
            data[s] = (b, f, held)
            info.append(
                dict(symbol=s, bars=len(z), fees=len(f), reserved=held, corrected=count)
            )
        except ValueError as ex:
            info.append(dict(symbol=s, excluded=str(ex)))
    return data, info


if __name__ == "__main__":
    import sys

    earlier, raw, folder = map(Path, sys.argv[1:4])
    local = "--local" in sys.argv
    files(earlier, raw, local)
    repairs(earlier, raw, folder, local)
    d, info = frames(earlier, raw, folder)
    print("verified", len(d), "excluded", [z for z in info if "excluded" in z])
