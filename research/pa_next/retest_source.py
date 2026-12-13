"""Read-only public inputs for failed retest study. Raw downloads are optional for replay."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

import numpy as np

from archive import HERE, LIMITS, fetch_one, inventory, retrieve, utc
from verify_minute import require

PROTOCOL = json.loads((HERE / "retest_protocol.json").read_text())
COINS = PROTOCOL["crypto"]
STOCKS = PROTOCOL["stock"]
DATES = {
    name: tuple(utc(s) // 1000 for s in pair)
    for name, pair in PROTOCOL["samples"].items()
}


def candles(folder, s, lo, hi, step):
    require(
        s in COINS + STOCKS
        and step in (60, 14400)
        and lo % step == hi % step == 0
        and utc("2022-01-01") // 1000 <= lo < hi <= DATES["late"][1]
    )
    dest = folder / f"{s}_{step}_{lo}_{hi}.npy"
    if not dest.exists():
        cursor = hi
        rows = []
        while cursor > lo:
            args = dict(
                instId=s + "-USDT-SWAP",
                bar="1m" if step == 60 else "4H",
                limit=min(300, (cursor - lo) // step),
                after=cursor * 1000,
            )
            url = "https://www.okx.com/api/v5/market/history-candles?" + urlencode(args)
            for j in range(4):
                d = json.loads(retrieve(url))
                if d.get("code") == "0":
                    break
                time.sleep(2**j)
            require(d.get("code") == "0" and d["data"])
            block = [(int(r[0]) // 1000, *map(float, r[1:])) for r in d["data"]]
            require(max(x[0] for x in block) < cursor)
            cursor = min(x[0] for x in block)
            rows.extend(x for x in block if x[0] >= lo)
        a = np.array(sorted(rows), float)
        require(np.array_equal(a[:, 0], np.arange(lo, hi, step)))
        with dest.open("xb") as f:
            np.save(f, a, allow_pickle=False)
    return np.load(dest, allow_pickle=False)


def funding(folder, names, start, end):
    links = {}
    for j in range(0, len(names), 5):
        links.update(inventory(names[j : j + 5], start, end, 3))
    with ThreadPoolExecutor(5) as pool:
        hashes = dict(pool.map(lambda p: fetch_one(folder, p), links.items()))
    require(all(len(x) == 64 for x in hashes.values()))
    print(start, end, len(hashes), flush=True)


def initial(raw):
    raw.mkdir(exist_ok=True)
    LIMITS["www.okx.com"] = 0.52

    def four(s):
        candles(raw, s, utc("2022-01-01") // 1000, DATES["new"][1], 14400)

    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(four, s) for s in COINS]
        jobs.append(
            pool.submit(
                candles,
                raw,
                "ETH",
                utc("2024-07-01") // 1000,
                utc("2024-08-01") // 1000,
                14400,
            )
        )
        funding(raw, COINS, "2022-01-01", "2022-04-01")
        funding(raw, COINS, "2024-07-01", "2024-08-01")
        for start, end in [
            ("2026-02-01", "2026-06-01"),
            ("2026-06-01", "2026-10-01"),
            ("2026-10-01", "2026-12-01"),
        ]:
            funding(raw, ["AAPL", "SPY"], start, end)
        for j in jobs:
            j.result()
    print("candles", len(list(raw.glob("*.npy"))), flush=True)
