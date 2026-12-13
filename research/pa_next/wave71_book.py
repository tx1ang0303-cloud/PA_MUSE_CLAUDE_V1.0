"""Causal composite five-slot account with shared loss and pending-order constraints."""

from collections import Counter, defaultdict

from trend70_account import size
from verify_minute import require
from wave71_rank import DAY, FOUR, midnight
from wave71_trade import Trade


class Book:
    def __init__(self, specs, rule, *, trade_type=Trade):
        self.trade_type = trade_type
        self.live = {}
        self.specs = specs
        self.rule = rule
        self.settled = self.equity = self.opening = self.high = 500.0
        self.dd = 0.0
        self.maxslots = 0
        self.log = []
        self.trades = []
        self.reasons = Counter()
        self.days = []
        self.frozen = False

    def cancel(self, s, t, reason):
        h = self.live.pop(s)
        require(not h.start)
        self.reasons[reason] += 1
        self.log.append(
            {
                "t": t,
                "s": s,
                "decision": h.p.t,
                "action": reason,
                "score": h.p.score,
                "slots": len(self.live),
            }
        )

    def expire(self, t):
        for s, h in list(self.live.items()):
            if not h.start and t >= h.p.t + FOUR * 2:
                self.cancel(s, t, "expiry")

    def admit(self, p):
        if self.frozen:
            self.reasons["paused"] += 1
            return
        old = self.live.get(p.s)
        if old and old.start:
            self.reasons["held"] += 1
            return
        if not old and len(self.live) >= 5:
            options = [h for h in self.live.values() if not h.start]
            if not options:
                self.reasons["full"] += 1
                return
            old = min(options, key=lambda h: (h.p.score, h.p.s))
        if old and (not self.rule.replace or old.p.score >= p.score):
            self.reasons["priority"] += 1
            return
        kept = [h for h in self.live.values() if h is not old]
        reserve = sum(h.risk for h in kept)
        nominal = sum(h.nominal for h in kept)
        base = min(self.equity, self.settled, 500.0)
        info = self.specs[p.s]
        sizing = size(p, info, base, nominal, reserve)
        if sizing is None:
            self.reasons["budget"] += 1
            return
        if old:
            self.cancel(old.p.s, p.t + self.rule.delay, "replace")
        h = self.trade_type(p, self.rule, float(info["tickSz"]), sizing)
        self.live[p.s] = h
        require(
            len(self.live) <= 5
            and h.risk <= 0.0025 * base + 1e-8
            and reserve + h.risk <= 0.0125 * base + 1e-8
            and nominal + h.nominal <= 0.90 * base + 1e-8
        )
        self.maxslots = max(self.maxslots, len(self.live))
        self.log.append(
            {
                "t": p.t + self.rule.delay,
                "s": p.s,
                "decision": p.t,
                "action": "pending",
                "score": p.score,
                "slots": len(self.live),
                "base": base,
                "reserve": reserve + h.risk,
                "nominal": nominal + h.nominal,
                "risk": h.risk,
            }
        )

    def step(self, t, data, indices, rates, last):
        for s, h in list(self.live.items()):
            a = data[s][0]
            i = indices[s]
            if i >= len(a) or a[i, 0] != t:
                i = a[:, 0].searchsorted(t)
            real = i < len(a) and a[i, 0] == t
            indices[s] = i + int(real)
            was = h.start
            h.step(t, a[i] if real else None, rates[s].get(t, 0.0), last)
            if not was and h.start:
                self.log.append(
                    {
                        "t": t,
                        "s": s,
                        "decision": h.p.t,
                        "action": "fill",
                        "score": h.p.score,
                        "slots": len(self.live),
                    }
                )
            if h.tag and h.start:
                self.trades.append(h.ledger())
                self.settled += h.cash
                del self.live[s]
                self.log.append(
                    {
                        "t": t + self.rule.bar,
                        "s": s,
                        "decision": h.p.t,
                        "action": "exit",
                        "score": h.p.score,
                        "slots": len(self.live),
                    }
                )
            elif h.tag or (last and not h.start):
                self.cancel(s, t + self.rule.bar, h.tag or "end")
        self.equity = self.settled + sum(h.mark for h in self.live.values())
        self.high = max(self.high, self.equity)
        self.dd = max(self.dd, 100 * (1 - self.equity / self.high))
        if self.equity <= self.opening * 0.9925:
            self.frozen = True
            for s, h in list(self.live.items()):
                if not h.start:
                    self.cancel(s, t + self.rule.bar, "daily")


def run(ps, data, specs, rates, rule, lo, hi, *, trade_type=Trade, book_type=Book):
    book = book_type(specs, rule, trade_type=trade_type)
    seq = defaultdict(list)
    for p in ps:
        if lo <= p.t and p.t + rule.delay < hi:
            seq[p.t + rule.delay].append(p)
    indices = defaultdict(int)
    require(rule.delay in [0, 900] and rule.bar in [60, 900])
    for t in range(lo, hi, rule.bar):
        if t == midnight(t):
            book.opening = book.equity
            book.frozen = False
        if t % FOUR == 0:
            book.expire(t)
        for p in sorted(seq[t], key=lambda p: (-p.score, p.s)):
            if rule.delay:
                a = data[p.s][0]
                i = a[:, 0].searchsorted(p.t)
                if i == len(a) or a[i, 0] != p.t:
                    book.reasons["delay_gap"] += 1
                    continue
                r = a[i]
                top, low = (2, 3) if p.side == 1 else (3, 2)
                if r[5] > 0 and (
                    p.side * (r[top] - p.entry) >= 0 or p.side * (r[low] - p.stop) <= 0
                ):
                    book.reasons["missed"] += 1
                    continue
            book.admit(p)
        if book.live:
            book.step(t, data, indices, rates, t + rule.bar == hi)
        if (t + rule.bar + 28800) % DAY == 0:
            book.days.append(
                {
                    "t": t + rule.bar,
                    "equity": book.equity,
                    "settled": book.settled,
                    "change": book.equity - book.opening,
                    "dd": book.dd,
                    "paused": int(book.frozen),
                }
            )
    require(
        not book.live
        and abs(book.equity - 500 - sum(z["net"] for z in book.trades)) < 1e-7
    )
    require(
        sum(map(len, seq.values())) == len(book.trades) + sum(book.reasons.values())
    )
    return book
