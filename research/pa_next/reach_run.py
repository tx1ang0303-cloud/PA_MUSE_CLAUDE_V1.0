"""Rebuild PA33 paths from archived slices before testing reachability."""

from pathlib import Path

from entry_queue import paired
from entry_study import simulate
from follow_run import prepare
from verify_minute import require

SAMPLES = {
    "past": ("earlier", "early_bank", "fq"),
    "middle": ("bridge", "bridge_bank", "mq"),
    "late": ("inputs", "bank", "oq"),
}


def run(root, dest, sample, action):
    src, bank, q = SAMPLES[sample]
    base = root / "parent"
    view = dest / (sample + "View")
    paths = dest / (sample + "Path")
    dest.mkdir(exist_ok=True)
    depth = root / "depth.json" if sample == "late" else None
    if action == "prepare":
        prepare(base / src, base / bank, root / (sample + ".npz"), view, paths)
        for f in paths.iterdir():
            require(f.read_bytes() == (root / paths.name / f.name).read_bytes())
    elif action == "accounts":
        simulate(
            view,
            base / bank,
            dest / sample,
            depth=depth,
            timing=paths,
            follow=True,
            reach=True,
        )
    elif action == "queue":
        paired(view, base / bank, dest / q, timing=paths, follow=True, reach=True)
    elif action == "final":
        paired(
            view,
            base / bank,
            dest / (q + "Batch"),
            timing=paths,
            follow=True,
            reach=True,
            final=True,
        )
    else:
        raise ValueError("unknown action")


if __name__ == "__main__":
    import sys

    root, dest, *args = sys.argv[1:]
    for sample in args or SAMPLES:
        for action in ("prepare", "accounts", "queue", "final"):
            run(Path(root), Path(dest), sample, action)
