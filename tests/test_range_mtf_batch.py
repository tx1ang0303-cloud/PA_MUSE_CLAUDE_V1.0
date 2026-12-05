"""Fixed universe scheduling tests with injected public candles. No network."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from research import range_mtf_batch as batch
from research.range_mtf_pool import SYMBOLS, STOCK_SYMBOLS, CRYPTO_SYMBOLS

ASOF = 1_800_000_000_000
SOXL = "SOXL-USDT-SWAP"
BTC = "BTC-USDT-SWAP"


def fake_page(tf, end, count, *, symbol):
    seconds = {"1s": 1, "1m": 60, "5m": 300}[tf]
    return [[end-k*seconds*1000,99,100,98,99,seconds,seconds,seconds,1]
            for k in range(1,count+1)]


class Clock:
    def __init__(self, now=0):
        self.now = now
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, amount):
        self.sleeps.append(amount)
        self.now += amount


class BatchControls(unittest.TestCase):
    def test_subset(self):
        self.assertEqual(batch.select_symbols(), SYMBOLS)
        self.assertEqual(batch.select_symbols("BTC-USDT-SWAP , soxl"), (SOXL, BTC))
        for spec in ("", " , ", "SOXL SOXL-USDT-SWAP", "AAPL", "SOXL;cat", "BTC-USDT"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                batch.select_symbols(spec)

    def test_each_symbol_gets_first_slot_once(self):
        first = []
        for i in range(16):
            order = batch.dispatch_order(SYMBOLS, ASOF+i*batch.FIVE_MS)
            self.assertEqual(set(order),set(SYMBOLS))
            self.assertEqual(sum(s in STOCK_SYMBOLS for s in order[:4]), 2)
            first.append(order[0])
        self.assertEqual(set(first),set(SYMBOLS))
        self.assertEqual(len(STOCK_SYMBOLS),8)
        self.assertEqual(len(CRYPTO_SYMBOLS),8)

    def test_anchor_selection(self):
        for offset,delay in [(-5,8),(0,3),(2,1),(4,0),(120,0)]:
            clock=Clock(ASOF/1000+offset)
            self.assertEqual(batch.select_anchor(clock, clock.sleep), ASOF)
            self.assertEqual(clock.sleeps, [delay] if delay else [])
        clock=Clock(ASOF/1000-5)
        with self.assertRaisesRegex(ValueError,"not closed"):
            batch.select_anchor(clock, lambda _:None)

    def test_one_gate_for_all_clients_and_fallback(self):
        clock=Clock()
        fetch=batch.PacedFetch(lambda *a,**k:clock(), monotonic=clock, sleep=clock.sleep)
        self.assertEqual(fetch(symbol=SOXL),0)
        self.assertAlmostEqual(fetch(symbol=BTC),.35)
        self.assertAlmostEqual(fetch(symbol=SOXL),.70)
        self.assertEqual(fetch.requests,3)
        clock.now=90
        with self.assertRaises(TimeoutError):
            fetch(symbol=BTC)
        self.assertEqual(fetch.requests,3)

    def test_cli_precedence_and_exit_codes(self):
        cases = [([], (BTC,), "complete",0),
                 (["--symbols","soxl,btc"], (SOXL,BTC), "partial",3),
                 (["--symbols","soxl"], (SOXL,), "failed",1)]
        for argv,selected,status,rc in cases:
            with patch.dict(os.environ, {"PA_RANGE_MTF_SYMBOLS":"btc"}), \
                    patch.object(batch,"run_batch",return_value={"status":status}) as invoked, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(batch.main(argv),rc)
                invoked.assert_called_once_with(None,selected)
        with patch.dict(os.environ, {"PA_RANGE_MTF_SYMBOLS":"INVALID"}), \
                patch.object(batch,"run_batch") as invoked, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            batch.main([])
        invoked.assert_not_called()


class Dispatch(unittest.TestCase):
    def setUp(self):
        p=patch.object(batch, "REQUEST_INTERVAL",0)
        p.start()
        self.addCleanup(p.stop)

    def test_fixed_anchor_independent_real_pipelines(self):
        from research.range_mtf_journal import journal_path
        lock = threading.Lock()
        ticks=iter(range(100))
        def clock():
            with lock:
                return ASOF/1000+4+next(ticks)*.1
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"PA_CRYPTO_ENABLED":"false"}):
            out=batch.run_batch(Path(tmp), fetch=fake_page,clock=clock)
            self.assertEqual(out["counts"],dict(complete=16,partial=0,failed=0))
            self.assertEqual(out["requests"],32)
            self.assertEqual(out["asof_ms"],ASOF)
            generated=[]
            for symbol in SYMBOLS:
                obs=out["results"][symbol]["observation"]
                self.assertEqual((obs["asof_ms"],obs["symbol"]),(ASOF,symbol))
                self.assertGreater(obs["generated_ms"],ASOF)
                self.assertEqual(obs["outcome"],"observe")
                self.assertTrue(journal_path(Path(tmp),symbol).is_file())
                generated.append(obs["generated_ms"])
            self.assertEqual(len(set(generated)),16)
            json.dumps(out,allow_nan=False)

    def test_partial_and_exception_do_not_affect_siblings(self):
        def fetch(tf,end,n,*,symbol):
            if symbol==BTC or (symbol==SOXL and tf=="1s"):
                raise RuntimeError("private detail")
            return fake_page(tf,end,n,symbol=symbol)
        def run(selection):
            return batch.run_batch(symbols=selection,fetch=fetch,clock=lambda:ASOF/1000+5)
        out=run("btc soxl ETH")
        self.assertEqual(out["status"],"partial")
        self.assertEqual(out["counts"],dict(complete=1,partial=1,failed=1))
        self.assertEqual(out["results"][BTC]["status"],"failed")
        self.assertEqual(out["results"][SOXL]["status"],"partial")
        self.assertNotIn("private detail",json.dumps(out))
        self.assertEqual(run("btc")["status"],"failed")

    def test_four_symbols_concurrent_without_worker_fanout(self):
        active=peak=0
        lock=threading.Lock()
        barrier=threading.Barrier(4)
        def fetch(tf,end,n,*,symbol):
            nonlocal active,peak
            if tf=="5m":
                with lock:
                    active+=1
                    peak=max(active,peak)
                barrier.wait(timeout=3)
                with lock:
                    active-=1
            return fake_page(tf,end,n,symbol=symbol)
        out=batch.run_batch(fetch=fetch,clock=lambda:ASOF/1000+5)
        self.assertEqual(out["status"],"complete")
        self.assertEqual(peak,4)


if __name__ == "__main__":
    unittest.main()
