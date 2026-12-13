"""PA61: use the PA52 importer with more warm-up, preserving the PA52 defaults."""

import sys
from pathlib import Path

from archive import utc
from opening_paths import prepare_rows
from probe_archive import RIGHT, previous_sessions
from probe_history import freeze, make_rows
from verify_minute import require

FIRST = (2022, 1, 1)
BOUND = [
    utc(f"{y}-{m:02d}-01") // 1000
    for y in range(2022, 2025)
    for m in range(1, 13)
    if utc(f"{y}-{m:02d}-01") // 1000 <= RIGHT
]
LEFT = BOUND[1]
START = BOUND[12]
OPTS = {"first": FIRST, "left": LEFT, "bounds": BOUND}


def sessions():
    return list(previous_sessions(FIRST))


def prepare(src, out):
    out.mkdir()
    rows, stats = make_rows(src, **OPTS)
    require(rows and all(LEFT <= r["end"] < RIGHT for r in rows))
    prepare_rows(src, out, rows, stats)


if __name__ == "__main__":
    op = sys.argv[1]
    args = list(map(Path, sys.argv[2:]))
    if op == "freeze":
        freeze(*args, **OPTS, history=2700)
    elif op == "prepare":
        prepare(*args)
    else:
        raise SystemExit("freeze MONTHS INPUTS | prepare INPUTS PATHS")
