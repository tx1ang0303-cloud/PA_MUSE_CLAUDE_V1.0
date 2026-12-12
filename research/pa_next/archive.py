"""Download public monthly OKX research inputs for offline verification only."""

import argparse
import concurrent.futures as futures
import hashlib
import io
import json
import re
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

TZ = timezone(timedelta(hours=8))
HERE = Path(__file__).resolve().parent
LIMITS = {"www.okx.com": 0.49, "static.okx.com": 0.14}
locks = {k: threading.Lock() for k in LIMITS}
last = {k: 0.0 for k in LIMITS}


def utc(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp() * 1000)


def retrieve(url):
    u = urllib.parse.urlparse(url)
    host = u.hostname
    if host not in LIMITS or u.scheme != "https":
        raise ValueError("unexpected source")
    for attempt in range(4):
        with locks[host]:
            delay = LIMITS[host] - (time.monotonic() - last[host])
            if delay > 0:
                time.sleep(delay)
            last[host] = time.monotonic()
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; PA-history-study/1.0)"
                },
            )
            with urllib.request.urlopen(req, timeout=18) as response:
                if urllib.parse.urlparse(response.geturl()).hostname not in LIMITS:
                    raise ValueError("unexpected redirect")
                return response.read(12_000_000)
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def inventory(symbols, start, end, module):
    params = dict(
        module=module,
        instType="SWAP",
        instFamilyList=",".join(s + "-USDT" for s in symbols),
        dateAggrType="monthly",
        begin=utc(start),
        end=utc(end) - 1,
    )
    url = (
        "https://www.okx.com/api/v5/public/market-data-history?"
        + urllib.parse.urlencode(params)
    )
    output = json.loads(retrieve(url))
    if output["code"] != "0":
        raise ValueError(output.get("msg"))
    for row in output["data"][0]["details"]:
        for item in row["groupDetails"]:
            sym = item["filename"].split("-")[0]
            if sym not in symbols:
                raise ValueError("symbol mismatch")
            month = item["filename"][-11:-4]
            if not (start[:7] <= month < end[:7]):
                continue
            if (
                item["filename"]
                != f"{sym}-USDT-SWAP-{'fundingrates' if module == 3 else 'candlesticks'}-{month}.zip"
                or urllib.parse.urlparse(item["url"]).path.split("/")[-1]
                != item["filename"]
            ):
                raise ValueError("unexpected archive")
            yield item["filename"], item["url"]


def fetch_one(dest, pair):
    filename, url = pair
    if (
        not re.fullmatch(
            r"[A-Z0-9]+-USDT-SWAP-(?:candlesticks|fundingrates)-202[23456]-(?:0[1-9]|1[0-2])\.zip",
            filename,
        )
        or urllib.parse.urlparse(url).path.split("/")[-1] != filename
    ):
        raise ValueError("unexpected archive name")
    f = dest / filename
    try:
        data = f.read_bytes() if f.exists() else retrieve(url)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if (
                len(z.infolist()) != 1
                or z.infolist()[0].file_size > 20_000_000
                or z.testzip()
            ):
                raise ValueError("invalid archive")
        if not f.exists():
            with f.open("xb") as w:
                w.write(data)
        return filename, hashlib.sha256(data).hexdigest()
    except (ValueError, OSError, zipfile.BadZipFile) as e:
        return filename, "ERROR " + str(e)[:90]


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    study = json.loads((HERE / "pools.json").read_text())
    names = [
        s
        for key in ("core", "extra")
        for side in ("crypto", "stock")
        for s in study[key][side]
    ]
    table = folder / "archive-index.json"
    if table.exists():
        manifest = json.loads(table.read_text())
    else:
        manifest = {}
        for i in range(0, len(names), 5):
            for a, b in (("2026-01-01", "2026-09-01"), ("2026-09-01", "2026-12-01")):
                for m in (2, 3):
                    manifest.update(inventory(names[i : i + 5], a, b, m))
            print("inventory", i, len(manifest), flush=True)
        table.write_text(json.dumps(manifest, indent=1))
    print("total", len(manifest), flush=True)
    failed = 0
    inputs = sorted(
        manifest.items(), key=lambda e: (names.index(e[0].split("-")[0]), e[0][-11:])
    )
    with (
        futures.ThreadPoolExecutor(6) as pool,
        (folder / "archive-checks.txt").open("w") as out,
    ):
        jobs = [pool.submit(fetch_one, folder, item) for item in inputs]
        for n, j in enumerate(futures.as_completed(jobs), 1):
            key, status = j.result()
            failed += int(status.startswith("ERROR"))
            print(key, status, file=out, flush=True)
            if n % 100 == 0 or status.startswith("ERROR"):
                print(n, key, status[:26], flush=True)
    if failed or len(manifest) != 1712:
        raise ValueError("archive set incomplete")
    print("done", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("destination", type=Path)
    main(a.parse_args().destination)
