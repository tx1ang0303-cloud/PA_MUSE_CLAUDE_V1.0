"""Omissions and two simultaneous prior quantity caps for PA54."""

import sys
from pathlib import Path

from fade_study import ARMS, BASE, manifest
from step_sensitivity import examine


def run(root, replay, dest, expected=None):
    manifest()
    examine(
        root / "inputs",
        replay,
        replay,
        dest,
        expected,
        filename="paths54.json",
        variants=(BASE, *ARMS),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
