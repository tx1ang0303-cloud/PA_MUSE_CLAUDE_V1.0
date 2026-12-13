"""Public OKX history supplement. Neither account access nor trading endpoints."""

import json
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from archive import retrieve
from entry_sources import verify
from recent_inputs import END, date, fetch, jobs
from verify_minute import require


def last_day(s, meta, raw):
    raw.mkdir(exist_ok=True)
    path = raw / (s + "_last.npy")
    if path.exists():
        return np.load(path)
    lo = date("12-12") - 4 * 900
    args = {"instId": s + "-USDT-SWAP", "bar": "15m", "limit": 300, "after": END * 1000}
    obj = json.loads(
        retrieve("https://www.okx.com/api/v5/market/history-candles?" + urlencode(args))
    )
    require(obj["code"] == "0")
    data = np.array(
        sorted(
            [int(r[0]) // 1000, *map(float, r[1:9])]
            for r in obj["data"]
            if int(r[0]) >= lo * 1000
        )
    )
    data = verify(data, 900, lo, END, float(meta[s]["ctVal"]))
    np.save(path, data)
    return data


def supplement(req, meta, raw):
    def request(r):
        s, lo, hi = r
        step = 60 if lo else 0
        return fetch(s, step, lo or date("11-28"), hi, meta[s], raw)

    jobs(sorted(set(req)), raw, request)


if __name__ == "__main__":
    import sys

    folder, raw = map(Path, sys.argv[1:])
    meta = json.loads((folder / "specs.json").read_text()) | json.loads(
        (folder / "stock_specs.json").read_text()
    )
    jobs(sorted(meta), raw, lambda s: last_day(s, meta, raw))
