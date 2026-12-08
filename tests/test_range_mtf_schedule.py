"""Scheduling contract. No child processes or network requests during tests."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import auto_trade_cycle as cycle
from ops import range_mtf_schedule as sched


class Launch(unittest.TestCase):
    def test_switch_is_independent_and_off_by_default(self):
        with patch.dict(os.environ, {"PA_CRYPTO_ENABLED": "false"}, clear=True):
            self.assertFalse(sched.enabled())
            for state in ("true", " 1 ", "on", "YES"):
                os.environ["PA_RANGE_MTF_ENABLED"] = state
                self.assertTrue(sched.enabled())
            for state in ("0", "false", "", "bogus"):
                os.environ["PA_RANGE_MTF_ENABLED"] = state
                with patch.object(subprocess, "Popen") as parent:
                    self.assertFalse(sched.enabled())
                    sched.launch()
                    self.assertEqual(sched.supervise(), 0)
                    parent.assert_not_called()

    def test_launch_outside_production_without_waiting(self):
        env = {"PA_RANGE_MTF_ENABLED": "true", "PA_RANGE_MTF_SYMBOLS":"BTC,SOXL", "LANG": "C.UTF-8", "PA_OKX_PROFILE": "live", "PA_BASE_DIR": "/production",
               "PA_GUARD_BASE": "/production", "PA_RANGE_STATE_DB": "test",
               "OKX_API_KEY": "dummy", "HOME": "/home/example"}
        with patch.dict(os.environ, env, clear=True), patch.object(sys, "platform", "linux"), \
                patch.object(subprocess, "Popen") as parent:
            sched.launch()
            parent.assert_called_once()
            self.assertEqual(parent.call_args.args[0], [sys.executable, "-I", "-B", str(sched.SCRIPT)])
            args = parent.call_args.kwargs
            self.assertEqual(args["cwd"], sched.ROOT)
            self.assertTrue(args["start_new_session"])
            self.assertTrue(args["close_fds"])
            self.assertEqual(args["env"], {"LANG": "C.UTF-8","PA_RANGE_MTF_SYMBOLS":"BTC,SOXL"})
            for stream in ("stdin", "stdout", "stderr"):
                self.assertEqual(args[stream], subprocess.DEVNULL)
            self.assertFalse(parent.return_value.method_calls)

    def test_launch_exception_cannot_prevent_original_cycle(self):
        order = []
        def start():
            order.append("start")
            raise OSError("simulated startup failure")
        with patch.object(sched, "launch", start), patch.object(
                cycle, "main", side_effect=lambda: order.append("original") or 42), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cycle.scheduled_main(), 42)
            self.assertEqual(order, ["start", "original"])


class Supervisor(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        self.output = self.root / "range_mtf_research"
        self.prod = self.root / "auto_trade.lock"
        self.prod.write_text("production", encoding="utf-8")
        self.lock = Mock()
        stack.enter_context(patch.dict(sys.modules, fcntl=SimpleNamespace(LOCK_EX=2, LOCK_NB=4,
                                                                          flock=self.lock)))
        stack.enter_context(patch.object(sched, "OUTPUT", self.output))
        stack.enter_context(patch.object(sched, "ROOT", self.root))
        stack.enter_context(patch.object(sched, "enabled", return_value=True))
        self.worker = stack.enter_context(patch.object(subprocess, "run"))
        self.worker.return_value = SimpleNamespace(returncode=0)

    def status(self):
        return json.loads((self.output / "scheduler_status.json").read_text())

    def test_nonblocking_lock_and_private_output_path(self):
        self.assertEqual(sched.supervise(), 0)
        fd, flags = self.lock.call_args.args
        self.assertEqual(Path(fd.name), self.output / ".observer.lock")
        self.assertEqual(flags, 6)
        self.assertTrue(fd.closed)
        self.assertEqual(self.prod.read_text(), "production")
        args, kw = self.worker.call_args
        self.assertEqual(args[0], [sys.executable, "-E", "-s", "-B", "-m",
                                   "research.range_mtf_batch", "--journal", str(self.output)])
        self.assertEqual(kw["cwd"], self.root)
        self.assertEqual(kw["timeout"], 120)
        self.assertTrue(kw["close_fds"])
        self.assertEqual(Path(kw["stdout"].name), self.output / "last_run.log")
        self.assertEqual(self.status()["state"], "ok")
        self.assertEqual(self.status()["returncode"], 0)
        self.assertIsNotNone(self.status()["finished_ms"])

    def test_duplicate_skips_without_erasing_active_status(self):
        self.output.mkdir()
        sched._status(10, "running")
        self.lock.side_effect = BlockingIOError
        self.assertEqual(sched.supervise(), 0)
        self.worker.assert_not_called()
        self.assertEqual(self.status()["state"], "running")
        self.assertEqual(self.status()["started_ms"], 10)

    def test_timeout_and_start_failure_release_lock(self):
        for exc, state in [(subprocess.TimeoutExpired("test", 120), "timeout"), (OSError(), "error")]:
            with self.subTest(state=state):
                self.worker.side_effect = exc
                self.assertNotEqual(sched.supervise(), 0)
                self.assertTrue(self.lock.call_args.args[0].closed)
                self.assertEqual(self.status()["state"], state)
        self.worker.side_effect = None
        self.assertEqual(sched.supervise(), 0)

    def test_partial_batch_is_visible(self):
        self.worker.return_value.returncode = 3
        self.assertEqual(sched.supervise(), 3)
        self.assertEqual(self.status()["state"], "partial")

    def test_child_nonzero_exposes_status(self):
        self.worker.return_value.returncode = 2
        self.assertNotEqual(sched.supervise(), 0)
        self.assertEqual(self.status()["returncode"], 2)
        self.assertEqual(self.status()["state"], "error")


if __name__ == "__main__":
    unittest.main()
