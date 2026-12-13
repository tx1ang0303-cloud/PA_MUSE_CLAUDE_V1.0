"""Combining ranked pools must preserve the original causal order and membership."""

import unittest

from room_mixed import rerank, union


def row(symbol, market="crypto", volume=100, session=1):
    return {
        "session": str(session),
        "market": market,
        "prior": str(volume),
        "symbol": symbol,
        "rank": "1",
    }


class Mixed(unittest.TestCase):
    def test_conflicts_fail_closed(self):
        with self.assertRaises(ValueError):
            union({"a": 1}, {"a": 1})
        with self.assertRaises(ValueError):
            list(rerank([row("BTC")], [row("BTC")]))

    def test_rank_limits_by_market(self):
        a = [row(f"c{i:02}", volume=i + 1) for i in range(24)]
        b = [row(f"a{i:02}", volume=i + 1) for i in range(24)]
        z = list(rerank(a, b + [row("B", "stock")]))
        self.assertEqual(len(z), 25)
        self.assertEqual(z[0]["symbol"], "a23")
        self.assertEqual(z[1]["symbol"], "c23")
        self.assertEqual(z[23]["rank"], "24")
        self.assertEqual(z[-1]["rank"], "1")

    def test_session_isolation(self):
        a = [row("x", session=1), row("x", session=2)]
        left = list(rerank(a, []))
        right = list(rerank(a, [row("z", session=2, volume=300)]))
        self.assertEqual(left[0], right[0])
        self.assertEqual(right[-1]["rank"], "2")

    def test_ranking_monotone(self):
        group = [row("x", volume=30), row("y", volume=3)]
        moved = list(rerank(group, [row("z", volume=25)]))
        self.assertEqual([r["symbol"] for r in moved], ["x", "z", "y"])
        self.assertEqual([int(r["rank"]) for r in moved], [1, 2, 3])
