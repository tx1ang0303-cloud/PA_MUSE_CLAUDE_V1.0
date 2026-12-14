"""Optional read-only Binance public archive retrieval. No exchange account needed."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from verify_minute import require

# A fixed panel of established contracts in the OKX research universe.
SYMS = [
    "BTC",
    "ETH",
    "BNB",
    "LTC",
    "XRP",
    "ADA",
    "BCH",
    "ETC",
    "LINK",
    "XLM",
    "TRX",
    "XTZ",
    "DOT",
    "UNI",
    "ATOM",
    "FIL",
    "AAVE",
    "DOGE",
    "SOL",
    "AVAX",
    "NEAR",
    "SUSHI",
    "COMP",
    "CRV",
]
MONTHS = [f"2021-{i:02d}" for i in range(1, 13)]
ROOT = "https://data.binance.vision/data/futures/um/monthly/"
lock = threading.Lock()
last = 0.0


def tasks():
    for month in MONTHS:
        for s in SYMS:
            pair = s + "USDT"
            for kind, folder, part in [
                ("k", "klines/", "15m/"),
                ("f", "fundingRate/", ""),
            ]:
                name = f"{pair}-{'15m' if kind == 'k' else 'fundingRate'}-{month}.zip"
                yield s, month, kind, name, ROOT + folder + pair + "/" + part + name


def get(url):
    global last
    with lock:
        delay = last + 0.17 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        last = time.monotonic()
    with urlopen(
        Request(url, headers={"User-Agent": "PA-research/1.0"}), timeout=14
    ) as r:
        require(
            urlparse(r.url).hostname == "data.binance.vision"
            and r.url.startswith("https://")
        )
        b = r.read(3_000_001)
        require(len(b) <= 3_000_000)
        return b


def fetch(dest, row):
    name, url = row[-2:]
    path = dest / name
    check = dest / (name + ".CHECKSUM")
    for i in range(3):
        try:
            ck = check.read_bytes() if check.exists() else get(url + ".CHECKSUM")
            h, n = ck.decode("ascii").split()
            require(n == name)
            if not check.exists():
                check.write_bytes(ck)
            blob = path.read_bytes() if path.exists() else get(url)
            require(sha256(blob).hexdigest() == h)
            if not path.exists():
                path.write_bytes(blob)
            return True
        except OSError as e:
            if getattr(e, "code", None) == 404 or i == 2:
                print(name, type(e).__name__, getattr(e, "code", ""), flush=True)
                return False
            time.sleep(2**i)
    return False


def main(dest):
    dest.mkdir(exist_ok=True)
    n = 0
    with ThreadPoolExecutor(6) as pool:
        for i, ok in enumerate(pool.map(lambda row: fetch(dest, row), tasks()), 1):
            n += int(ok)
            if i % 48 == 0:
                print("archives", i, n, flush=True)
    print("verified", n, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
