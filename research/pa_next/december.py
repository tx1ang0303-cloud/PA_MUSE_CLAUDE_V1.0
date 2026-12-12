"""Pinned public OKX history pages only. Never send credentials or order requests."""

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from archive import HERE, LIMITS, retrieve, utc
from stage_study import specs

START = utc("2026-11-27") // 1000
JOIN = utc("2026-12-01") // 1000
CUT = utc("2026-12-09") // 1000
END = utc("2026-12-12") // 1000


def universe():
    whole = specs()
    fresh = json.loads((HERE / "final_holdout.json").read_text())
    if set(whole) & set(fresh) or len(whole | fresh) != 283:
        raise ValueError("wrong population")
    return whole | fresh


def query(sym, step, until):
    url = "https://www.okx.com/api/v5/"
    args = {"instId": sym + "-USDT-SWAP"}
    if step:
        url += "market/history-candles"
        args.update(bar={60: "1m", 900: "15m"}[step], limit=300)
    else:
        url += "public/funding-rate-history"
        args.update(limit=100)
    args["after"] = int(until * 1000)
    for attempt in range(3):
        obj = json.loads(retrieve(url + "?" + urlencode(args)))
        if obj.get("code") == "0":
            return obj["data"]
        time.sleep(2**attempt)
    raise ValueError("market unavailable " + sym)


def fetch(sym, step, first, last):
    records = []
    cursor = last
    while cursor > first:
        a = query(sym, step, cursor)
        if not a:
            raise ValueError(f"empty {step} page {sym} at {cursor}")
        if step:
            if any(r[8] != "1" for r in a):
                raise ValueError("unconfirmed " + sym)
            rows = [(int(r[0]) / 1000, *map(float, r[1:5]), float(r[7])) for r in a]
        else:
            if any(r["instId"] != sym + "-USDT-SWAP" for r in a):
                raise ValueError("funding identity")
            rows = [(int(r["fundingTime"]) / 1000, float(r["realizedRate"])) for r in a]
        if max(r[0] for r in rows) >= cursor:
            raise ValueError("paging " + sym)
        cursor = min(r[0] for r in rows)
        records.extend(r for r in rows if r[0] >= first)
    b = np.asarray(sorted(records), dtype=float)
    validate(b, step, first, last)
    return b


def validate(b, step, first, last):
    if (
        b.ndim != 2
        or len(b) == 0
        or not np.isfinite(b).all()
        or (np.diff(b[:, 0]) <= 0).any()
    ):
        raise ValueError("invalid order")
    if step:
        if b.shape[1] != 6 or not np.array_equal(b[:, 0], np.arange(first, last, step)):
            raise ValueError(
                f"coverage {step}: expected {(last - first) // step}, got {len(b)}"
            )
        _, o, h, l, c, v = b.T
        if not (
            (l > 0) & (l <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (v >= 0)
        ).all():
            raise ValueError("OHLC")
    elif (
        b.shape[1] != 2
        or b[0, 0] < first
        or b[-1, 0] >= last
        or (b[:, 0] % 60).any()
        or np.diff(np.r_[first, b[:, 0], last]).max() > 28800
    ):
        raise ValueError("funding coverage")


def collect(dest, requests):
    dest.mkdir(parents=True, exist_ok=True)
    symbols = universe()
    LIMITS["www.okx.com"] = 0.26

    def job(req):
        s, step, t, u = req
        if (
            s not in symbols
            or step not in (0, 60, 900)
            or not START - 7 * 86400 <= t < u <= END
        ):
            raise ValueError("bad market request")
        f = dest / f"{s}_{step}_{t}_{u}.npy"
        try:
            if not f.exists():
                data = fetch(s, step, t, u)
                with f.open("xb") as w:
                    np.save(w, data, allow_pickle=False)
            validate(np.load(f, allow_pickle=False), step, t, u)
            return f.name, hashlib.sha256(f.read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError) as exc:
            return f.name, "ERROR " + str(exc)[:120]

    errors = []
    with ThreadPoolExecutor(5) as pool, (dest / "checks.txt").open("w") as log:
        for i, (k, h) in enumerate(pool.map(job, requests)):
            print(k, h, file=log, flush=True)
            if h.startswith("ERROR"):
                errors.append((k, h))
            if i % 30 == 0:
                print(i + 1, k, len(errors), flush=True)
    if errors:
        raise ValueError(str(errors[:10]))
    print("ready", len(requests), flush=True)


def aggregates():
    return [(s, 900, JOIN - 86400, CUT) for s in sorted(universe())]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    collect(cli.parse_args().output, aggregates())
