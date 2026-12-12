"""Public minute and funding archives. No account access."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from archive import HERE, fetch_one, inventory, utc
from prepare import compress, parse, universe


def process(s, files, inputs, out, stock, warmup=False, listing_ms=None):
    def load(kind):
        z = sorted(k for k in files if ("-" + kind + "-") in k)
        a = np.concatenate([parse(inputs / k, files[k], s, kind) for k in z])
        if np.any(np.diff(a[:, 0]) <= 0):
            raise ValueError("timestamp order " + s)
        return a, [k[-11:-4] for k in z]

    a, months = load("candlesticks")
    f, fees = load("fundingrates")
    year, last = (2026, 11) if stock else (2025, 12)
    if warmup:
        year, last = 2024, 12
    # Some listings have only a few hours in month one. Require the first
    # recorded funding exactly at the next archive boundary, before any setup.
    stub = (
        listing_ms is not None
        and fees == months[1:]
        and a[0, 0] * 1000 == int(listing_ms)
        and f[0, 0] == utc(fees[0] + "-01") // 1000
        and 0 < f[0, 0] - a[0, 0] <= 8 * 3600
    )
    if (months != fees and not stub) or months != [
        f"{year}-{i:02d}" for i in range(int(months[0][-2:]), last + 1)
    ]:
        raise ValueError("archive list " + s + " " + repr([months, fees]))
    if a[-1, 0] + 60 != utc("2026-12-01" if stock else f"{year + 1}-01-01") // 1000:
        raise ValueError("archive end " + s)
    np.save(out / (s + ".npy"), a)
    np.savez(out / (s + ".npz"), bars=compress(a), funding=f)
    return dict(
        symbol=s,
        first=int(a[0, 0]),
        last=int(a[-1, 0]),
        minutes=len(a),
        lost=int((np.diff(a[:, 0]) // 60 - 1).sum()),
        fees=len(f),
        fee_start=int(f[0, 0] - a[0, 0]),
        fee_end=int(a[-1, 0] - f[-1, 0]),
        max_fee_gap=int(np.diff(f[:, 0]).max()),
    )


def main(
    inputs,
    out,
    stock=False,
    warmup=False,
    reserved=False,
    repeat=None,
    fresh=None,
    holdout=False,
):
    if holdout and not fresh:
        raise ValueError("choose a holdout year")
    if sum((stock, warmup, reserved, bool(repeat), bool(fresh))) > 1:
        raise ValueError("choose one archive group")
    inputs.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    names = [s for s, (_, m) in universe().items() if m == "crypto"]
    periods = [("2025-01-01", "2025-07-01"), ("2025-07-01", "2026-01-01")]
    if stock:
        names = list(json.loads((HERE / "confirmation.json").read_text()))
        periods = [("2026-02-01", "2026-07-01"), ("2026-07-01", "2026-12-01")]
    if warmup:
        meta = json.loads((HERE / "products.json").read_text())
        names = [s for s in names if int(meta[s]["listTime"]) < utc("2025-01-01")]
        periods = [("2024-08-01", "2025-01-01")]
    if reserved:
        names = list(json.loads((HERE / "reserved.json").read_text()))
        periods = [("2026-01-01", "2026-07-01"), ("2026-07-01", "2026-12-01")]
    if repeat:
        names = list(json.loads((HERE / "replication.json").read_text()))
        if repeat == 2025:
            names.extend(
                s
                for s, r in json.loads((HERE / "reserved.json").read_text()).items()
                if r["instCategory"] == "1"
            )
        elif repeat == 2026:
            periods = [("2026-01-01", "2026-07-01"), ("2026-07-01", "2026-12-01")]
        else:
            raise ValueError("unknown repeat year")
    if fresh:
        specs = json.loads(
            (HERE / ("final_holdout.json" if holdout else "untouched.json")).read_text()
        )
        names = [
            s for s, r in specs.items() if fresh == 2026 or r["instCategory"] == "1"
        ]
        if fresh == 2026:
            periods = [("2026-01-01", "2026-07-01"), ("2026-07-01", "2026-12-01")]
    manifest = inputs / "index.json"
    if not manifest.exists():
        links = {}
        for i in range(0, len(names), 5):
            for start, end in periods:
                for typ in (2, 3):
                    links.update(inventory(names[i : i + 5], start, end, typ))
        manifest.write_text(json.dumps(links, indent=1))
    links = json.loads(manifest.read_text())
    if warmup:
        # Early archived months include non-final records. Keep only the fixed
        # late-2024 training window, including when reusing an older inventory.
        links = {k: u for k, u in links.items() if "2024-08" <= k[-11:-4] <= "2024-12"}
    print(len(links), "archives", flush=True)
    tasks = {}
    rows = []
    with (
        ThreadPoolExecutor(6) as net,
        ProcessPoolExecutor(4) as cpu,
        (inputs / "checks.txt").open("w") as log,
    ):
        jobs = {
            s: [
                net.submit(fetch_one, inputs, (k, u))
                for k, u in sorted(links.items())
                if k.startswith(s + "-")
            ]
            for s in names
        }
        for i, s in enumerate(names):
            files = dict(j.result() for j in jobs[s])
            for k, d in files.items():
                print(k, d, file=log, flush=True)
            if not files or any(v.startswith("ERROR") for v in files.values()):
                print("missing", s, flush=True)
                continue
            tasks[s] = cpu.submit(
                process,
                s,
                files,
                inputs,
                out,
                stock or reserved or repeat == 2026 or fresh == 2026,
                warmup,
            )
            if i % 5 == 0:
                print("fetched", i + 1, s, flush=True)
        for s, r in tasks.items():
            try:
                rows.append(r.result())
            except Exception as e:
                print(s, repr(e), flush=True)
    if len(rows) != len(names):
        raise ValueError("incomplete history")
    (out / "checks.json").write_text(json.dumps(rows, indent=1))
    print(
        "ready",
        len(rows),
        sum(r["minutes"] for r in rows),
        sum(r["fees"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("cache", type=Path)
    ap.add_argument("--stock", action="store_true")
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--reserved", action="store_true")
    ap.add_argument("--repeat", type=int, choices=(2025, 2026))
    ap.add_argument("--fresh", type=int, choices=(2025, 2026))
    ap.add_argument("--holdout", action="store_true")
    p = ap.parse_args()
    main(p.source, p.cache, p.stock, p.warmup, p.reserved, p.repeat, p.fresh, p.holdout)
