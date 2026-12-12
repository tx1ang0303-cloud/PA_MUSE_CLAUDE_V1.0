import unittest
from decimal import Decimal as D

from book_check import depth_decision, execute, update


class Depth(unittest.TestCase):
    def setUp(self):
        self.book = {"bids": {}, "asks": {}}
        update(
            self.book,
            dict(
                action="snapshot",
                asks=[["101", "1"], ["102", "3"]],
                bids=[["100", "2"], ["99", "4"]],
            ),
        )

    def test_multi_level(self):
        a = execute(self.book, 1, D(2), D(101))
        self.assertEqual((a["vwap"], a["full"], a["allowed_qty"]), (101.5, 0, 1))
        b = execute(self.book, -1, D(4), D(99))
        self.assertEqual((b["vwap"], b["full"], b["allowed_qty"]), (99.5, 1, 4))

    def test_delete_and_overwrite(self):
        update(
            self.book, dict(action="update", asks=[["101", "0"]], bids=[["100", "3"]])
        )
        self.assertEqual(self.book["asks"], {102: "3"})
        self.assertEqual(self.book["bids"][100], "3")
        update(
            self.book, dict(action="snapshot", asks=[["20", "10"]], bids=[["19", "4"]])
        )
        self.assertEqual(self.book["bids"], {19: "4"})

    def test_cross(self):
        update(self.book, dict(action="update", asks=[["97", "2"]], bids=[]))
        with self.assertRaises(ValueError):
            execute(self.book, -1, D(1), D(100))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            execute(self.book, 1, D(10), D(200))
        with self.assertRaises(ValueError):
            update(self.book, dict(action="update", asks=[["98", "-1"]], bids=[]))

    def test_veto(self):
        r = dict(
            decision_ms=1400,
            trigger_ms=1000,
            book_ms=1350,
            expires_ms=1500,
            quantity=D("8.6"),
            available=D("8.6"),
            complete=True,
        )
        self.assertEqual(depth_decision(**r), "depth_only")
        for arg, status in [
            ({"decision_ms": 1500}, "expired"),
            ({"book_ms": 1000}, "stale"),
            ({"book_ms": 1100}, "stale"),
            ({"book_ms": 1401}, "stale"),
            ({"available": D("8.59")}, "insufficient"),
            ({"available": D("NaN")}, "unknown"),
            ({"complete": None}, "unknown"),
        ]:
            self.assertEqual(depth_decision(**(r | arg)), status)
