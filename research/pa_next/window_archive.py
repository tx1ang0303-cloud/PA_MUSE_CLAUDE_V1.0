"""Optional public history for PA24. No private endpoints or trading credentials."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from archive import HERE, fetch_one, inventory
from earlier import process
from verify_minute import require


def collect(dest, cache, specs):
    groups = json.loads((HERE / "window_symbols.json").read_text())
    base = json.loads(specs.read_text())
    dest.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    for name, first, last in (
        ("I", "2026-10-01", "2026-12-01"),
        ("back", "2024-08-01", "2025-01-01"),
    ):
        names = list(groups[name])
        index = dest / (name + "_index.json")
        if not index.exists():
            links = {}
            for i in range(0, len(names), 5):
                for kind in (2, 3):
                    links.update(inventory(names[i : i + 5], first, last, kind))
            index.write_text(json.dumps(links, indent=1))
        links = json.loads(index.read_text())
        require({k.split("-")[0] for k in links} == set(names))
        print(name, len(names), len(links), flush=True)
        with (
            ThreadPoolExecutor(6) as net,
            ProcessPoolExecutor(3) as cpu,
            (dest / (name + "_checks.txt")).open("w") as f,
        ):
            pending = {
                s: [
                    net.submit(fetch_one, dest, pair)
                    for pair in sorted(links.items())
                    if pair[0].startswith(s + "-")
                ]
                for s in names
            }
            jobs = {}
            for i, s in enumerate(names):
                files = dict(j.result() for j in pending[s])
                for k, v in files.items():
                    print(k, v, file=f, flush=True)
                if not files or any(v.startswith("ERROR") for v in files.values()):
                    print("archive failed", s, flush=True)
                    continue
                listing = (base if name == "back" else groups["I"])[s]["listTime"]
                jobs[s] = cpu.submit(
                    process, s, files, dest, cache, name == "I", name == "back", listing
                )
                if i % 10 == 0:
                    print(name, i, flush=True)
            rows = []
            for s, task in jobs.items():
                try:
                    rows.append(task.result())
                except Exception as exc:
                    print("verification failed", s, repr(exc), flush=True)
            require(len(rows) == len(names))
            (cache / (name + "_checks.json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ["dest", "cache", "specs"]:
        cli.add_argument(key, type=Path)
    a = cli.parse_args()
    collect(a.dest, a.cache, a.specs)
