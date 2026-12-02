"""Rebuild structural range decisions from public bars and replay orders and exits offline."""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Repository with the r4.0.1 engineering patch applied")
    parser.add_argument("--out", required=True, type=Path, help="Directory for generated decisions and event ledgers")
    parser.add_argument("--data", type=Path, default=HERE.parent / "consolidated_history")
    parser.add_argument("--meta", type=Path, default=HERE / "instrument_contracts.json")
    parser.add_argument("--tz-wheel-dir", type=Path, help="Optional directory containing a local tzdata wheel")
    args = parser.parse_args()

    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    generated = dest / "inputs"
    shared = ["--repo", str(args.repo.resolve()), "--data", str(args.data.resolve()),
              "--meta", str(args.meta.resolve())]
    if args.tz_wheel_dir:
        shared += ["--tz-wheel-dir", str(args.tz_wheel_dir.resolve())]
    for name in ("export_signals.py", "export_runner.py"):
        subprocess.run([sys.executable, "-B", str(HERE / name), *shared, "--workers", "1",
                        "--out", str(generated)], check=True)
    subprocess.run([sys.executable, "-B", str(HERE / "replay_events.py"), *shared,
                    "--signals", str(generated / "desired.jsonl.gz"),
                    "--runner-events", str(generated / "runner_events.jsonl"), "--out", str(dest)], check=True)


if __name__ == "__main__":
    main()
