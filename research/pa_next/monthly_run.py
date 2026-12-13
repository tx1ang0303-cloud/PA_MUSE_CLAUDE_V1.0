"""Rebuild the monthly and rolling studies locally. Requires no network or credentials."""

import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import numpy as np

from attempt_run import inventory
from compare import export, loadcsv
from recent_extend import extend
from recent_inputs import dec_rank, rd, universe
from recent_pack import combine
from verify_minute import require


def local(sym, step, lo, hi, spec, raw):
    path = raw / f"{sym}_{step}_{lo}_{hi}.npy"
    if path.parent != raw or not path.is_file():
        raise ValueError("Missing local observation")
    return np.load(path, allow_pickle=False)


def check_profiles(rows):
    def at(name):
        return [
            {k: v for k, v in r.items() if k not in ("profile", "nominal")}
            for r in rows
            if r["profile"] == name
        ]

    # A fixed regression check for this snapshot, not an assumption about new data.
    require(at("CURRENT") and at("CURRENT") == at("AMOUNT"))
    require(at("RISK") and at("RISK") == at("BOTH"))


def replay(data, out):
    out.mkdir()
    raw, frozen = data / "decraw", data / "dec_meta"
    require(
        {n: h for n, h in inventory(raw).items() if n.endswith(".npy")}
        == rd(frozen / "hashes.json")
    )
    require(
        loadcsv(raw / "dec_rank.csv")
        == [{k: str(v) for k, v in r.items()} for r in dec_rank(data)]
    )
    _, specs = universe(data, frozen)
    require(specs == rd(raw / "specs.json"))
    extend(data, raw, frozen, out / "tail", read=local)
    src = out / "input"
    combine(data, out / "tail", src)
    full = data / "pa41_starts.csv"
    export(src / "prior.csv", [r for r in loadcsv(full) if r["start"] == "2026-09-01"])
    copyfile(data / "original_depth.json", src / "depth.json")

    def run(script, *args):
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                Path(__file__).with_name(script),
                *args,
            ],
            check=True,
        )

    run("recent_replay.py", src, out / "recent")
    run("monthly_capacity.py", data, full, out / "monthly")
    run("recent_sizing.py", data, src, out / "recent", out / "monthly", out / "sizing")
    for key in ("sizes", "months", "budgets", "fills"):
        rows = loadcsv(out / "sizing" / (key + ".csv"))
        check_profiles(rows)
        if key in ("months", "sizes"):
            require(len(rows) == (2900 if key == "months" else 1800))


def compare(out, ref):
    actual, expected = inventory(out), inventory(ref)
    diff = sorted(
        k for k in set(expected) | set(actual) if expected.get(k) != actual.get(k)
    )
    if diff:
        raise ValueError((len(diff), diff[:8]))
    print("Verified", len(actual), "output files")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("monthly_run.py INPUT NEW_OUTPUT [REFERENCE]")
    p, target = map(Path, sys.argv[1:3])
    replay(p, target)
    if len(sys.argv) == 4:
        compare(target, Path(sys.argv[3]))
