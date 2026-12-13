"""Chronological reference account plus smaller, independently budgeted books."""

import hashlib
from collections import defaultdict
from pathlib import Path

from entry78_signal import ARMS, BAR, Entry, Position, resolve
from entry78_signal import check as check_main
from verify_minute import require
from wave71_book import Book
from wave71_rank import DAY, FOUR, midnight


def check():
    check_main()
    p = Path(__file__).with_name("entry78_addendum.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "a798a4140fd61a646d8eb4a92808825fe6b66f61fd2d1412cf618bc3a7f9df9d"
    )


class Filtered(Book):
    def __init__(self, specs, rule):
        super().__init__(specs, rule, trade_type=Position)
        self.offers = 0

    def sync(self, pending, t):
        for s, h in list(self.live.items()):
            other = pending.get(s)
            if other and other.p.identity == h.p.identity:
                continue
            require(not h.start)
            self.cancel(s, t, "reference")

    def offer(self, t, control, plan):
        p = control.p
        require(
            not control.start
            and p.identity == plan.identity
            and t == plan.t + self.rule.delay
            and t < p.origin + 2 * FOUR
        )
        require(
            plan.entry == p.entry
            and plan.stop == p.stop
            and p.s not in self.live
            and len(self.live) < 5
        )
        self.offers += 1
        if self.frozen:
            self.reasons["paused"] += 1
            return
        base = min(500.0, self.equity, self.settled)
        nominal = control.nominal + sum(z.nominal for z in self.live.values())
        reserve = control.risk + sum(z.risk for z in self.live.values())
        if (
            control.risk > 0.0025 * base + 1e-8
            or nominal > 0.90 * base + 1e-8
            or reserve > 0.0125 * base + 1e-8
        ):
            self.reasons["budget"] += 1
            return
        self.live[p.s] = Position(
            plan,
            self.rule,
            control.tick,
            (control.lots, control.u, control.risk, control.nominal),
        )
        self.maxslots = max(self.maxslots, len(self.live))
        self.log.append(
            {
                "t": t,
                "s": p.s,
                "decision": plan.t,
                "action": "pending",
                "score": p.score,
                "slots": len(self.live),
                "base": base,
                "nominal": nominal,
                "risk": control.risk,
                "reserve": reserve,
            }
        )


def mirror(cases, original, data, specs, rates, opts, lo, hi, *, policies=None):
    # Optional mapping selects an existing execution policy for each entry screen.
    if policies is None:
        policies = {k: k for k in ARMS}
    require(
        set(policies) == set(cases)
        and policies["guard"] == "guard"
        and all(v in ARMS for v in policies.values())
    )
    variants = tuple(k for k in policies if k != "guard")
    rule = Entry(**opts)
    guard = Book(specs, rule, trade_type=Position)
    books = {
        "guard": guard,
        **{k: Filtered(specs, Entry(gate=policies[k], **opts)) for k in variants},
    }
    seq = defaultdict(list)
    offers = defaultdict(list)
    for arm, book in books.items():
        book.indices = defaultdict(int)
        for p in resolve(cases[arm], original, policies[arm], rule.delay, hi):
            require(lo <= p.origin)
            if arm == "guard":
                seq[p.t + rule.delay].append(p)
            else:
                offers[p.t + rule.delay].append((arm, p))
    for t in range(lo, hi, rule.bar):
        if t == midnight(t):
            for b in books.values():
                b.opening = b.equity
                b.frozen = False
        if t % FOUR == 0:
            guard.expire(t)
        if t in seq:
            for p in sorted(seq[t], key=lambda p: (-p.score, p.s)):
                if rule.delay:
                    a = original[p.s][0]
                    i = a[:, 0].searchsorted(p.t)
                    if i == len(a) or a[i, 0] != p.t:
                        guard.reasons["delay_gap"] += 1
                        continue
                    r = a[i]
                    top, low = (2, 3) if p.side == 1 else (3, 2)
                    if r[5] > 0 and (
                        p.side * (r[top] - p.entry) >= 0
                        or p.side * (r[low] - p.stop) <= 0
                    ):
                        guard.reasons["missed"] += 1
                        continue
                guard.admit(p)
        # Before this bar, only previously issued permits and dated gates exist.
        if t % BAR == 0:
            for k in variants:
                if books[k].live:
                    books[k].sync(guard.live, t)
            for k, q in sorted(offers.get(t, ()), key=lambda x: (-x[1].score, x[1].s)):
                intent = guard.live.get(q.s)
                if intent and not intent.start and intent.p.identity == q.identity:
                    books[k].offer(t, intent, q)
        if guard.live:
            for b in books.values():
                if b.live:
                    b.step(t, data, b.indices, rates, t + rule.bar == hi)
            if guard.frozen:
                for k in variants:
                    if books[k].live:
                        books[k].sync(guard.live, t + rule.bar)
        if (t + rule.bar + 28800) % DAY == 0:
            for b in books.values():
                b.days.append(
                    {
                        "t": t + rule.bar,
                        "equity": b.equity,
                        "settled": b.settled,
                        "change": b.equity - b.opening,
                        "dd": b.dd,
                        "paused": int(b.frozen),
                    }
                )
    control = {(r["s"], r["origin"], r["side"]): r for r in guard.trades}
    for arm, b in books.items():
        require(
            not b.live
            and b.maxslots <= 5
            and abs(b.equity - 500 - sum(r["net"] for r in b.trades)) < 1e-7
        )
        n = sum(map(len, seq.values())) if arm == "guard" else b.offers
        require(n == len(b.trades) + sum(b.reasons.values()))
        for r in b.trades:
            old = control[r["s"], r["origin"], r["side"]]
            require(
                all(
                    old[k] == r[k]
                    for k in (
                        "start",
                        "fill",
                        "lots",
                        "u",
                        "risk",
                        "stop",
                        "part",
                        "partial",
                        "end",
                        "exit",
                        "net",
                        "fees",
                        "funding",
                        "floor",
                        "tag",
                    )
                )
            )
    return books
