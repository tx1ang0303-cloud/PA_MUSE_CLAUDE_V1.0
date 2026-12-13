"""Offline PA39 replication with a clean destination. No HTTP or broker operations."""

import hashlib
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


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
        name, tape, control, periods = args
        path = out / name
        call("attempt_study", src / tape, path)
        if control:
            shutil.copyfile(
                src / (name + "_depth.json"), path / "evidence" / "depth.json"
            )
            call("attempt_study", src / tape, path, "stock")
        call("attempt_verify", src / tape, path)
        if control:
            call("session_study", src / tape, out / control, *periods)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(
            pool.map(
                sample,
                [
                    (
                        "original",
                        "inputs",
                        "baseline",
                        ["new", "past", "middle", "late", "transfer"],
                    ),
                    ("additional", "extra", "control", ["past", "middle", "late"]),
                    ("reconstructed", "revised", None, []),
                ],
            )
        )
    shared = [
        src / "inputs",
        src / "extra",
        out / "original",
        out / "additional",
        out / "full",
    ]
    call("attempt_pool", *shared)
    call("attempt_matched", *shared, out / "baseline", out / "control")


def inventory(root):
    if not root.is_dir():
        raise ValueError("Missing reproduction tree")
    result = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            with p.open("rb") as stream:
                result[p.relative_to(root).as_posix()] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
    if not result:
        raise ValueError("Empty reproduction")
    return result


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("attempt_run.py INPUTS NEW_OUTPUT [REFERENCE]")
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
