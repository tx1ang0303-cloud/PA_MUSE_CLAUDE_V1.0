"""Prepare validated public archive months for an earlier crypto-only challenge."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from archive import utc
from compare import export
from prepare import parse
from verify_minute import require

LEFT = utc("2023-10-01") // 1000
RIGHT = utc("2024-09-01") // 1000
BOUND = [
    utc(f"{y}-{m:02d}-01") // 1000
    for y in range(2022, 2025)
    for m in range(1, 13)
    if LEFT <= utc(f"{y}-{m:02d}-01") // 1000 <= RIGHT
]


def previous_sessions(first=(2023, 9, 1)):
    # NYSE cash clock as in PA46. ICE holiday release 2021-12-27.
    closed = {
        "20220117",
        "20220221",
        "20220415",
        "20220530",
        "20220620",
        "20220704",
        "20220905",
        "20221124",
        "20221226",
        "20230102",
        "20230116",
        "20230220",
        "20230407",
        "20230529",
        "20230619",
        "20230704",
        "20230904",
        "20231123",
        "20231225",
        "20240101",
        "20240115",
        "20240219",
        "20240329",
        "20240527",
        "20240619",
        "20240704",
    }
    early = {"20221125", "20230703", "20231124", "20240703"}
    t = datetime(*first, 9, 30, tzinfo=ZoneInfo("America/New_York"))
    while t.timestamp() < RIGHT:
        date = t.strftime("%Y%m%d")
        if t.weekday() < 5 and date not in closed:
            start = int(t.timestamp())
            yield start, start + 60 * (210 if date in early else 390)
        t += timedelta(days=1)


def get_month(pair, dest):
    candle, funding = map(Path, pair)
    symbol = candle.name.split("-USDT-SWAP-")[0]
    ym = candle.stem[-7:]
    start = utc(ym + "-01") // 1000
    end = next(v for v in BOUND if v > start)

    def digest(p):
        return sha256(p.read_bytes()).hexdigest()

    row = {
        "symbol": symbol,
        "month": ym,
        "candle": digest(candle),
        "funding": digest(funding),
        "status": "ok",
        "bars": 0,
        "rates": 0,
    }
    try:
        price = parse(candle, row["candle"], symbol, "candlesticks")
        carry = parse(funding, row["funding"], symbol, "fundingrates")
    except ValueError as exc:
        if str(exc) == "bad input":
            row["status"] = "incomplete_fields"
            return row
        if not str(exc).startswith("OHLC "):
            raise
        row["status"] = "invalid_ohlc_or_flag"
        return row
    row.update(bars=len(price), rates=len(carry))
    if not np.array_equal(price[:, 0], np.arange(start, end, 60)):
        row["status"] = "minute_coverage"
    elif (
        not len(carry)
        or carry[0, 0] < start
        or carry[-1, 0] >= end
        or np.diff(carry[:, 0]).min() <= 0
        or np.diff(np.r_[start, carry[:, 0], end]).max() > 28800
    ):
        row["status"] = "funding_coverage"
    else:
        np.save(dest / (symbol + "_" + ym + ".npy"), price)
        np.save(dest / (symbol + "_" + ym + "_fees.npy"), carry)
    return row


def archive(cache, specs, dest):
    dest.mkdir()
    data = json.loads(cache.read_text(encoding="utf-8"))
    meta = json.loads(specs.read_text())
    rows = []
    for n in sorted(data):
        if "-candlesticks-" not in n or not "2023-09" <= n[-11:-4] <= "2024-08":
            continue
        f = n.replace("-candlesticks-", "-fundingrates-")
        symbol = n.split("-USDT-SWAP-")[0]
        if f in data and symbol in meta and meta[symbol]["market"] == "crypto":
            require(Path(data[n]).name == n and Path(data[f]).name == f)
            rows.append((data[n], data[f]))
    with ThreadPoolExecutor(5) as ex:
        info = list(ex.map(lambda p: get_month(p, dest), rows))
    export(dest / "archive.csv", info)
    names = sorted({x["symbol"] for x in info if x["status"] == "ok"})
    (dest / "specs.json").write_text(
        json.dumps({k: meta[k] for k in names}, sort_keys=True)
    )
    print(
        "valid",
        len(names),
        sum(r["status"] == "ok" for r in info),
        len(info),
        flush=True,
    )


if __name__ == "__main__":
    archive(*map(Path, sys.argv[1:]))
