"""Offline PA41 replication with a clean destination. No HTTP or broker operations."""

import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from attempt_run import inventory


def replay(src, out):
    out.mkdir()
    code = Path(__file__).resolve().parent

    def call(name, *args):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                str(code / (name + ".py")),
                *map(str, args),
            ],
            check=True,
        )

    def sample(args):
        name, tape = args
        path = out / name
        call("level_study", src / tape, path)
        if name != "reconstructed":
            shutil.copyfile(src / (name + "_depth.json"), path / "evidence/depth.json")
            call("level_study", src / tape, path, "stock")
        call("level_verify", src / tape, path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                sample,
                [
                    ("original", "inputs"),
                    ("additional", "extra"),
                    ("rolling", "broad"),
                    ("holdout", "reserve"),
                    ("reconstructed", "revised"),
                ],
            )
        )
    call("level_pool", src, out, out)
    call("level_diagnose", out)


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("level_run.py INPUTS NEW_OUTPUT [REFERENCE]")
    src, out = map(Path, sys.argv[1:3])
    replay(src, out)
    if len(sys.argv) == 4:
        expected = inventory(Path(sys.argv[3]))
        got = inventory(out)
        diff = sorted(
            k for k in expected.keys() | got.keys() if expected.get(k) != got.get(k)
        )
        if diff:
            raise ValueError("output mismatch " + str(diff[:8]))
        print("All", len(got), "replication files matched.")
