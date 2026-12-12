"""Validate and hash every complete public member. No filesystem extraction."""

import argparse
import gzip
import hashlib
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from depth_public import archive_name, tasks
from verify_minute import require


def integrity(p):
    with p.open("rb") as f:
        h = hashlib.file_digest(f, "sha256").hexdigest()
    if p.suffix == ".gz":
        n = 0
        with gzip.open(p, "rb") as src:
            while block := src.read(4 * 1024 * 1024):
                n += len(block)
                require(n <= 16 * 1024**3)
        require(n > 0)
    else:
        with zipfile.ZipFile(p) as z:
            require(
                len(z.infolist()) == 1
                and 0 < z.infolist()[0].file_size < 4 * 1024**3
                and z.testzip() is None
            )
    return (p.name, h, p.stat().st_size)


def audit(sample, folder, out, jobs):
    files = [folder / archive_name(*t) for t in tasks(sample)]
    require(all(p.is_file() for p in files))
    with ProcessPoolExecutor(jobs) as pool:
        log = list(pool.map(integrity, files))
    with out.open("x") as f:
        for name, h, size in log:
            print(name, h, size, file=f)
    print(len(log), "verified", sum(r[2] for r in log))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("sample", "folder", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--jobs", type=int, default=4)
    a = cli.parse_args()
    audit(a.sample, a.folder, a.out, a.jobs)
