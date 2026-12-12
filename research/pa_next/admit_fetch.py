"""Bounded public OKX market history only. No private endpoints."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from archive import LIMITS
from compare import loadcsv
from december import CUT, END, JOIN, START, fetch, validate


def file(folder, s, step, a, b):
    return folder / f"{s}_{step}_{a}_{b}.npy"


def collect(dest, requests, symbols, log):
    dest.mkdir(exist_ok=True)
    LIMITS["www.okx.com"] = 0.165
    jobs = sorted(set(requests))

    def task(job):
        s, step, a, b = job
        if (
            s not in symbols
            or step not in (0, 60, 900)
            or not START - 28800 <= a < b <= END
        ):
            raise ValueError("bad market window")
        target = file(dest, *job)
        try:
            if not target.exists():
                z = fetch(s, step, a, b)
                with target.open("xb") as stream:
                    np.save(stream, z, allow_pickle=False)
            validate(np.load(target, allow_pickle=False), step, a, b)
            return target.name, hashlib.sha256(target.read_bytes()).hexdigest()
        except (OSError, ValueError, KeyError, IndexError) as err:
            return target.name, "ERROR " + str(err)[:100]

    failed = []
    with ThreadPoolExecutor(5) as workers, (dest / log).open("w") as journal:
        for i, (n, h) in enumerate(workers.map(task, jobs)):
            print(n, h, file=journal, flush=True)
            if h.startswith("ERROR"):
                failed.append((n, h))
            if i % 50 == 0:
                print(i, len(jobs), len(failed), flush=True)
    print("jobs", len(jobs), "failures", len(failed), flush=True)
    if failed:
        raise ValueError(str(failed[:6]))


def first(meta, dest, previous, stocks):
    jobs = []
    for s, r in sorted(meta.items()):
        j = (s, 900, JOIN - 86400, CUT)
        old = file(previous, *j)
        copy = file(dest, *j)
        if old.exists() and not copy.exists():
            data = old.read_bytes()
            validate(np.load(old), *j[1:])
            dest.mkdir(exist_ok=True)
            copy.write_bytes(data)
        jobs.append(j)
        if s in stocks:
            jobs.append((s, 900, CUT, END))
    collect(dest, jobs, meta, "bars.txt")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("specs", "dest", "previous"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    stocks = {
        r["symbol"]
        for r in loadcsv(a.specs.with_name("catalog.csv"))
        if r["market"] == "stock"
    }
    first(json.loads(a.specs.read_text()), a.dest, a.previous, stocks)
