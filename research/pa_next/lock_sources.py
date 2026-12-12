"""Public monthly candlesticks and funding for listings omitted from the old panel."""

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from archive import TZ, fetch_one, inventory, utc
from compare import loadcsv
from edge_archive import read_month
from prepare import compress
from verify_minute import require


def universe(src):
    specs = json.loads((src / "specs.json").read_text())
    old = {r["symbol"] for r in loadcsv(src / "catalog.csv") if r["period"] == "2025"}
    more = {
        s: v
        for s, v in specs.items()
        if utc("2025-01-01") <= int(v["listTime"]) < utc("2026-01-01") and s not in old
    }
    require(len(more) == 82 and all(v["instCategory"] == "1" for v in more.values()))
    return more


def collect(src, dest):
    names = universe(src)
    dest.mkdir(exist_ok=True)
    table = dest / "index.json"
    if not table.exists():
        links = {}
        symbols = sorted(names)
        for month in (1, 5, 9):
            a = f"2025-{month:02}-01"
            b = f"2025-{month + 4:02}-01" if month < 9 else "2026-01-01"
            for i in range(0, len(symbols), 5):
                sub = [
                    s for s in symbols[i : i + 5] if int(names[s]["listTime"]) < utc(b)
                ]
                if not sub:
                    continue
                for module in (2, 3):
                    links.update(inventory(sub, a, b, module))
            print("inventory", month, len(links), flush=True)
        table.write_text(json.dumps(links, indent=1))
    links = json.loads(table.read_text())
    with ThreadPoolExecutor(6) as pool, (dest / "checks.txt").open("w") as file:
        futures = [pool.submit(fetch_one, dest, item) for item in sorted(links.items())]
        for i, f in enumerate(futures):
            name, h = f.result()
            print(name, h, file=file, flush=True)
            if i % 100 == 0 or h.startswith("ERROR"):
                print(i, len(futures), name, h[:45], flush=True)
    require("ERROR" not in (dest / "checks.txt").read_text())


def parse(s, v, dest, manifest, cache):
    opened = int(v["listTime"]) // 1000
    start = datetime.fromtimestamp(opened, TZ).month
    end = utc("2026-01-01") // 1000

    def read(kind):
        pieces = []
        for m in range(start, 13):
            key = f"{s}-USDT-SWAP-{kind}-2025-{m:02}.zip"
            if key not in manifest:
                # A first settlement can lie in the next month. Verify the
                # actual gap from the first traded minute below, no zero fill.
                if (
                    m == start
                    and m < 12
                    and kind == "fundingrates"
                    and utc(f"2025-{m + 1:02}-01") // 1000 - opened <= 28800
                ):
                    continue
                raise ValueError("missing " + key)
            a = read_month(dest / key, manifest[key], s, kind)
            if not len(a) or not np.isfinite(a).all():
                raise ValueError("missing rows " + key)
            lo = utc(f"2025-{m:02}-01") // 1000
            hi = utc(f"2025-{m + 1:02}-01") // 1000 if m < 12 else end
            if not (a[0, 0] >= lo and a[-1, 0] < hi):
                raise ValueError("timestamp " + key)
            pieces.append(a)
        return np.concatenate(pieces)

    try:
        raw = read("candlesticks")
        f = read("fundingrates")
        # Minute bars use interval starts. The first print may arrive after
        # listTime but within that very minute, or later in its 15m interval.
        if not opened // 60 * 60 <= raw[
            0, 0
        ] < opened // 900 * 900 + 900 or not np.array_equal(
            raw[:, 0], np.arange(raw[0, 0], end, 60)
        ):
            raise ValueError("minute gap or listing")
        if not np.allclose(
            raw[:, 5] * float(v["ctVal"]), raw[:, 7], rtol=1e-7, atol=1e-12
        ):
            raise ValueError("contract size")
        if not ((raw[:, 8] >= 0) & ((raw[:, 5] > 0) == (raw[:, 8] > 0))).all():
            raise ValueError("quote turnover")
        if (
            np.any(np.diff(f[:, 0]) <= 0)
            or np.max(np.diff(np.r_[raw[0, 0], f[:, 0], end])) > 28800
            or f[0, 0] < raw[0, 0]
        ):
            raise ValueError("funding gap")
        a = raw[:, [0, 1, 2, 3, 4, 8]].copy()
        np.save(cache / (s + ".npy"), a)
        np.savez(cache / (s + ".npz"), bars=compress(a), funding=f)
        return dict(
            symbol=s,
            minutes=len(a),
            funding=len(f),
            start=int(a[0, 0]),
            start_delay=int(a[0, 0] - opened),
            first_fee_delay=int(f[0, 0] - a[0, 0]),
        )
    except ValueError as e:
        return dict(symbol=s, excluded=str(e))


def verify(src, dest, cache):
    meta = universe(src)
    cache.mkdir()
    manifest = dict(
        line.split() for line in (dest / "checks.txt").read_text().splitlines()
    )
    require(set(manifest) == set(json.loads((dest / "index.json").read_text())))
    with ProcessPoolExecutor(3) as pool:
        futures = [
            pool.submit(parse, s, meta[s], dest, manifest, cache) for s in sorted(meta)
        ]
        report = [f.result() for f in futures]
    (cache / "coverage.json").write_text(json.dumps(report, indent=1))
    print(
        "verified",
        sum("minutes" in r for r in report),
        "excluded",
        [r for r in report if "excluded" in r],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    src, dest, cache = map(Path, sys.argv[1:4])
    if "--local" not in sys.argv:
        collect(src, dest)
    verify(src, dest, cache)
