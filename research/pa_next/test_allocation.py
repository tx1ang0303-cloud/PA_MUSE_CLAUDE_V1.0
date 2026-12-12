import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from allocation import (
    Confirmation,
    PaperQueue,
    Plan,
    Request,
    Slot,
    Snapshot,
    propose,
    quality,
    valid_book,
)
from compare import trial
from safety import Intent, capacity

T = 90000


def request(symbol="ETH", goal=104, market="crypto", side=1):
    setup = "H2" if side == 1 else "L2"
    p = Plan(
        f"pa1/{market}/{symbol}/{T}/{setup}/{side}",
        symbol,
        market,
        setup,
        side,
        T,
        T + 900,
        100,
        100 - side,
        100 + side * (goal - 100),
        T + 3600 if market == "stock" else None,
        T,
        T - 7200,
        T - 3600,
        T - 1800,
    )
    return Request(p, 1, 1, True, T, True)


def position(sym):
    return Slot("position/" + sym, sym, "manual", "position", 1, 1, True, 1)


def pending(symbol="XRP", goal=102):
    x = request(symbol, goal)
    return Slot(
        x.plan.key, symbol, "system", "working", 1, 1, True, 0, "ID" + symbol, x
    )


def book(*rows):
    return Snapshot("demo", 10, T, 5, 5, tuple(rows), True, False, True)


def four():
    return tuple(position(sym) for sym in ("NVDA", "SOL", "TQQQ", "BTC"))


def handoff():
    old = pending()
    q = PaperQueue(book(*four(), old))
    x = request()
    assert q.submit(x).action == "await_cancel"
    return (
        q,
        Confirmation("demo", old.key, old.exchange_id, "cancelled", 0, True),
        replace(book(*four()), seq=11, now=T + 1),
        replace(x, checked_at=T + 1),
    )


class Five(unittest.TestCase):
    def test_cap_for_all(self):
        q = PaperQueue(book(*four()))
        self.assertEqual(
            q.submit(request("TSLA", market="stock")).action, "paper_reserve"
        )
        self.assertEqual(q.submit(request()).action, "hold")
        self.assertEqual(len(q.snapshot.slots), 5)
        self.assertFalse(
            capacity(
                [(p.symbol, 1, True) for p in q.snapshot.slots],
                Intent("x", "ADA", 1, 1, 1),
                100,
                complete=True,
                blocked=False,
            )
        )

    def test_quality_causal(self):
        self.assertGreater(quality(request().plan), quality(request("OP", 102).plan))
        for p in (
            replace(request().plan, known_at=T + 900),
            replace(request().plan, side=True),
            replace(request().plan, symbol="TSLA"),
            request("ARB", 101).plan,
        ):
            self.assertEqual(quality(p), 0)
        self.assertGreater(quality(request(side=-1).plan), 0)

    def test_disabled_and_incomplete(self):
        for changes in (
            {"risk_cap": 0},
            {"margin_cap": float("nan")},
            {"complete": False},
            {"locked": True},
            {"protection_ok": False},
            {"limit": 6},
            {"limit": True},
        ):
            self.assertEqual(
                propose(replace(book(), **changes), request()).action, "blocked"
            )
        for changes in (
            {"eligible": False},
            {"checked_at": T - 1},
            {"trigger_clear": False},
            {"margin": -1},
        ):
            self.assertEqual(
                propose(book(), replace(request(), **changes)).action, "blocked"
            )

    def test_group_and_margin(self):
        self.assertEqual(
            propose(book(*four()), request("SOXL", market="stock")).action, "hold"
        )
        self.assertEqual(
            propose(book(*four()), request("MSTR", market="stock")).action, "hold"
        )
        for field in ("risk", "margin"):
            self.assertEqual(
                propose(book(*four()), replace(request(), **{field: 1.1})).action,
                "hold",
            )

    def test_only_system_zero_fill(self):
        for fields in (
            {"owner": "manual"},
            {"owner": "external"},
            {"state": "partial", "filled": 0.1},
            {"state": "position", "filled": 1},
            {"state": "reserved"},
            {"version": "legacy"},
            {"request": None},
            {"role": "protection"},
            {"state": "cancel_pending"},
            {"verified": False},
        ):
            self.assertIn(
                propose(book(*four(), replace(pending(), **fields)), request()).action,
                ("hold", "blocked"),
            )

    def test_no_churn(self):
        for goal in (102, 103, 108):
            self.assertEqual(
                propose(book(*four(), pending(goal=goal)), request("ETH", 102)).action,
                "hold",
            )

    def test_select_weakest_feasible(self):
        weak = pending("ADA", 102)
        other = pending("COIN", 102.5)
        s = book(*four()[:3], weak, other)
        self.assertEqual(propose(s, request()).victim, weak.key)
        self.assertEqual(propose(s, request("BTC")).victim, other.key)
        self.assertEqual(propose(s, replace(request(), risk=2)).action, "hold")

    def test_cancel_holds_reservation(self):
        q, ack, new, x = handoff()
        self.assertEqual(len(q.snapshot.slots), 5)
        self.assertEqual(q.submit(request("ADA")).action, "blocked")
        self.assertEqual(q.confirm(ack, new, x).action, "paper_reserve")
        self.assertEqual(len(q.snapshot.slots), 5)
        self.assertEqual(q.confirm(ack, new, x).action, "blocked")
        self.assertEqual(q.submit(x).action, "duplicate")
        self.assertTrue(all(a in q.snapshot.slots for a in four()))

    def test_fill_before_cancel_or_timeout(self):
        for changes in (
            {"cumulative": 0.1},
            {"cumulative": True},
            {"state": "filled"},
            {"state": "timeout"},
            {"exchange_id": "another"},
            {"key": "bad"},
            {"account": "bad"},
            {"verified": False},
        ):
            q, ack, new, x = handoff()
            self.assertEqual(
                q.confirm(replace(ack, **changes), new, x).action, "reconcile"
            )
            self.assertTrue(q.frozen)
            self.assertEqual(len(q.snapshot.slots), 5)
            self.assertEqual(q.confirm(ack, new, x).action, "blocked")

    def test_refresh(self):
        for changes in (
            {"seq": 10},
            {"complete": False},
            {"account": "bad"},
            {"slots": four()[:-1]},
            {"slots": (*four(), pending())},
            {"locked": True},
            {"limit": 4},
        ):
            q, ack, new, x = handoff()
            self.assertEqual(
                q.confirm(ack, replace(new, **changes), x).action, "reconcile"
            )
        for changes in (
            {"margin_cap": 4.5},
            {"risk_cap": 4.5},
            {"slots": (*four(), position("ADA"))},
        ):
            q, ack, new, x = handoff()
            self.assertEqual(
                q.confirm(ack, replace(new, **changes), x).action, "abandon"
            )

    def test_stale_or_repriced(self):
        for change in (
            {"checked_at": T},
            {"trigger_clear": False},
            {"plan": request("ADA").plan},
            {"eligible": False},
        ):
            q, ack, new, x = handoff()
            self.assertEqual(
                q.confirm(ack, new, replace(x, **change)).action, "abandon"
            )
        q, ack, new, x = handoff()
        self.assertEqual(
            q.confirm(
                ack, replace(new, now=T + 900), replace(x, checked_at=T + 900)
            ).action,
            "abandon",
        )

    def test_batch(self):
        for inputs in (
            (request("OP", 102), request()),
            (request(), request("OP", 102)),
        ):
            q = PaperQueue(book(*four()))
            self.assertEqual(
                [r.action for r in q.batch(inputs)], ["paper_reserve", "hold"]
            )
            self.assertEqual(q.snapshot.slots[-1].symbol, "ETH")
        q = PaperQueue(book(*four(), pending()))
        self.assertEqual(
            [r.action for r in q.batch([request(), request("ADA")])], ["await_cancel"]
        )

    def test_concurrent(self):
        q = PaperQueue(book(*four()))
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(q.submit, [request("X" + str(i)) for i in range(48)])
            )
        self.assertEqual(sum(r.action == "paper_reserve" for r in results), 1)
        self.assertTrue(valid_book(q.snapshot))

    def test_expired_best_is_not_retroactively_replaced(self):
        high = request("ETH").plan
        low = request("ADA", 102).plan
        for policy in ("batch", "replace"):
            m, seq, _ = trial(
                [high, low],
                {(T, "ADA"): {"exit_end": T + 900}},
                1,
                policy,
                lambda _: True,
            )
            self.assertEqual(
                (m["selected"], m["filled"], seq[0]["symbol"]), (1, 0, "ETH")
            )


if __name__ == "__main__":
    unittest.main()
