"""Schedule one public range observation batch alongside the five-minute VM job.

The production process calls launch() before opening its lock. A detached
supervisor owns the research lock and bounds the lifetime of the worker.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
OUTPUT = ROOT / "range_mtf_research"
TIMEOUT_SECONDS = 120


def enabled():
    return os.environ.get("PA_RANGE_MTF_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}


def research_env():
    # The observation needs no broker profile, account, token or production paths.
    return {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "TZ", "SSL_CERT_FILE",
                                       "SSL_CERT_DIR", "PA_RANGE_MTF_SYMBOLS") if k in os.environ}


def launch():
    if not enabled() or sys.platform == "win32":
        return
    subprocess.Popen(
        [sys.executable, "-I", "-B", str(SCRIPT)], cwd=ROOT, env=research_env(),
        close_fds=True, start_new_session=True, stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _ms():
    return time.time_ns() // 1_000_000


def _status(started, state, rc=None):
    data = dict(started_ms=started, state=state, returncode=rc,
                finished_ms=None if state == "running" else _ms())
    path = OUTPUT / "scheduler_status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data) + "\n", encoding="utf-8")
    tmp.replace(path)


def supervise():
    if not enabled():
        return 0
    import fcntl

    OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (OUTPUT / ".observer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return 0
        start = _ms()
        _status(start, "running")
        try:
            # The CLI uses HTTPS directly, without subprocesses or account access.
            with (OUTPUT / "last_run.log").open("wb") as log:
                run = subprocess.run(
                    [sys.executable, "-E", "-s", "-B", "-m", "research.range_mtf_batch",
                     "--journal", str(OUTPUT)], cwd=ROOT, env=research_env(),
                    timeout=TIMEOUT_SECONDS, close_fds=True, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT,
                )
        except subprocess.TimeoutExpired:
            _status(start, "timeout")
            return 1
        except OSError:
            _status(start, "error")
            return 1
        _status(start, {0: "ok", 3: "partial"}.get(run.returncode, "error"), run.returncode)
        return run.returncode if run.returncode in (0, 3) else 1


if __name__ == "__main__":
    raise SystemExit(supervise())
