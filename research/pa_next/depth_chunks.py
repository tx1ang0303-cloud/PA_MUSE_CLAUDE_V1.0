"""Resumable public archive reader. Independently verify each Content-Range."""

import argparse
import os
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from archive import LIMITS, last, locks
from depth_public import archive_name, indexed, tasks


def fetch(folder, item):
    name = archive_name(*item)
    path = folder / name
    if path.exists():
        return
    url = indexed(*item)
    host = "static.okx.com"
    partial = folder / (name + ".chunks")
    offset = partial.stat().st_size if partial.exists() else 0
    total = None
    while total is None or offset < total:
        end = offset + 8 * 1024 * 1024 - 1
        for retry in range(4):
            try:
                with locks[host]:
                    wait = LIMITS[host] - (time.monotonic() - last[host])
                    if wait > 0:
                        time.sleep(wait)
                    last[host] = time.monotonic()
                req = urllib.request.Request(
                    url,
                    headers={
                        "Range": f"bytes={offset}-{end}",
                        "Accept-Encoding": "identity",
                        "User-Agent": "Mozilla/5.0 (compatible; PA-history-study/1.0)",
                    },
                )
                with urllib.request.urlopen(req, timeout=30) as f:
                    if urllib.parse.urlparse(f.geturl()).hostname != host:
                        raise ValueError("wrong host")
                    if f.status != 206:
                        raise ValueError("range response expected")
                    span, n = f.headers["Content-Range"].split("/")
                    n = int(n)
                    if (
                        not 0 < n <= 1024**3
                        or total is not None
                        and n != total
                        or span != f"bytes {offset}-{min(n - 1, end)}"
                    ):
                        raise ValueError("changed range")
                    total = n
                    chunk = f.read(end - offset + 2)
                    if len(chunk) != min(end + 1, n) - offset:
                        raise IOError("short range")
                    if offset == 0 and chunk[:2] != (b"\x1f\x8b" if item[2] else b"PK"):
                        raise ValueError("invalid header")
                break
            except Exception:
                if retry == 3:
                    raise
                time.sleep(2**retry)
        with partial.open("ab") as out:
            if out.tell() != offset:
                raise ValueError("concurrent writer")
            out.write(chunk)
        offset += len(chunk)
    if path.exists():
        raise ValueError("archive already present")
    os.rename(partial, path)
    print(name, total, flush=True)


def acquire(items, folder, jobs):
    failures = []
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(jobs) as pool:
        for item, f in [(item, pool.submit(fetch, folder, item)) for item in items]:
            try:
                f.result()
            except Exception as e:
                failures.append(item)
                print("failed", item, repr(e), flush=True)
    if failures:
        raise ValueError(failures)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("sample", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    a = cli.parse_args()
    acquire(tasks(a.sample), a.folder, a.jobs)
