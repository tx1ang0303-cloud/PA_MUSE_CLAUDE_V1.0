"""Offline build, full account, and replacement study."""

from pathlib import Path

from entry_queue import paired
from entry_study import simulate
from timing_bank import build
from timing_inputs import merge
from verify_minute import require


def prepare(src, bank, extra, view, folder):
    merge(src, bank, extra, view, follow=True)
    build(view, bank, folder, follow=True)


def full(view, bank, folder, out, *depth):
    require(len(depth) <= 1)
    simulate(
        view, bank, out, timing=folder, follow=True, depth=depth[0] if depth else None
    )


def queue(view, bank, folder, out):
    paired(view, bank, out, timing=folder, follow=True)


if __name__ == "__main__":
    import sys

    {"prepare": prepare, "run": full, "queue": queue}[sys.argv[1]](
        *map(Path, sys.argv[2:])
    )
