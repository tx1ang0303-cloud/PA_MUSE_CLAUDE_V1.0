"""Download public candles and funding for one fixed, disjoint research cohort."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from archive import HERE, fetch_one, inventory
from earlier import process


def download(dest, out, cohort="e"):
    if cohort not in ("e", "f", "g", "h"):
        raise ValueError("unknown group")
    names = json.loads((HERE / ("cohort_" + cohort + ".json")).read_text())
    dest.mkdir(exist_ok=True)
    out.mkdir(exist_ok=True)
    index = dest / "index.json"
    if not index.exists():
        links = {}
        for category in ("1", "3"):
            pool = [s for s, r in names.items() if r["instCategory"] == category]
            for i in range(0, len(pool), 5):
                for start, end in [
                    ("2026-01-01", "2026-07-01"),
                    ("2026-07-01", "2026-12-01"),
                ]:
                    if (category == "3" or cohort == "h") and end == "2026-07-01":
                        continue
                    for typ in (2, 3):
                        links.update(inventory(pool[i : i + 5], start, end, typ))
                print(category, i, len(links), flush=True)
        index.write_text(json.dumps(links, indent=1))
    links = json.loads(index.read_text())
    if {k.split("-")[0] for k in links} != set(names):
        raise ValueError("archive inventory does not match group")
    tasks = {}
    with (
        ThreadPoolExecutor(6) as net,
        ProcessPoolExecutor(4) as cpu,
        (dest / "checks.txt").open("w") as log,
    ):
        pending = {
            s: [
                net.submit(fetch_one, dest, (k, u))
                for k, u in sorted(links.items())
                if k.startswith(s + "-")
            ]
            for s in names
        }
        for i, s in enumerate(names):
            files = dict(j.result() for j in pending[s])
            for k, v in files.items():
                print(k, v, file=log, flush=True)
            if not files or any(v.startswith("ERROR") for v in files.values()):
                print("missing", s, flush=True)
                continue
            listing = names[s]["listTime"] if cohort in ("g", "h") else None
            tasks[s] = cpu.submit(
                process, s, files, dest, out, True, listing_ms=listing
            )
            if i % 5 == 0:
                print("archives", i, s, flush=True)
        rows = []
        for s, job in tasks.items():
            try:
                rows.append(job.result())
            except Exception as exc:
                print(s, repr(exc))
    if {r["symbol"] for r in rows} != set(names):
        raise ValueError("incomplete cohort data")
    (out / "checks.json").write_text(json.dumps(rows, indent=1))
    print(
        "verified",
        len(rows),
        sum(r["minutes"] for r in rows),
        sum(r["fees"] for r in rows),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("archives", type=Path)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--cohort", choices=["e", "f", "g", "h"], default="e")
    a = cli.parse_args()
    download(a.archives, a.cache, a.cohort)
