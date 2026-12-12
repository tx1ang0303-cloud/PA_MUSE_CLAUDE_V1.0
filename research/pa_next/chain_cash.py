"""Minute-close cash recognition for long and short linear swaps, offline only."""

import math
from collections import defaultdict

from verify_minute import require, same


def postings(trade, prices, rates, ct, bp):
    i, j = trade["entry_time"], trade["exit_end"]
    d = trade["side"]
    q = trade["qty"] * ct
    price = trade["entry"]
    half = trade["first"] or trade["trim"]
    require(i % 60 == 0 and j % 60 == 0 and half % 60 == 0)
    require(type(bp) is int and all(math.isfinite(x) for x in (price, q)))
    require(d in (-1, 1) and q > 0 and price > 0 and bp in (7, 14, 19))
    require(
        i < j and not (trade["first"] and trade["trim"]) and (not half or i <= half < j)
    )
    fee = bp / 10000
    yield i + 60, "entry_fee", -price * fee * q
    lo = rates[:, 0].searchsorted(i, side="right")
    hi = rates[:, 0].searchsorted(j)
    previous = i
    for t, r in rates[lo:hi]:
        require(previous < t < j and t % 60 == 0 and math.isfinite(r))
        previous = t
        k = prices[:, 0].searchsorted(t)
        require(k < len(prices) and prices[k, 0] == t and prices[k, 1] > 0)
        # Funding applies to the quantity before the first trade of this minute.
        outstanding = q / 2 if half and half < t else q
        yield int(t) + 60, "funding", float(-d * prices[k, 1] * outstanding * r)
    if half:
        px = trade["half"] if trade["first"] else trade["trim_px"]
        require(px > 0)
        q /= 2
        yield (
            half + 60,
            "first" if trade["first"] else "trim",
            q * (d * (px - price) - px * fee),
        )
    last = trade["final_px"]
    require(last > 0)
    yield j, "final", q * (d * (last - price) - last * fee)


class Journal:
    def __init__(self, tape, periods, bp):
        self.tape = tape
        self.periods = periods
        self.bp = bp
        self.pending = defaultdict(list)
        self.entries = []
        self.seen = set()
        self.clock = 0

    def register(self, trade):
        key, symbol = trade["key"], trade["symbol"]
        require(key not in self.seen and trade["entry_time"] >= self.clock)
        a, f = self.tape.prices(self.periods[key], symbol)
        ct = float(self.tape.meta[symbol]["ctVal"])
        events = list(postings(trade, a, f, ct, self.bp))
        same(math.fsum(value for _, _, value in events), trade["net"])
        for stamp, _, value in events:
            require(self.clock < stamp <= trade["exit_end"] and math.isfinite(value))
        self.seen.add(key)
        for stamp, kind, value in events:
            self.pending[stamp].append(
                dict(key=key, time=stamp, kind=kind, change=value)
            )

    def drain(self, now):
        require(now >= self.clock)
        self.clock = now
        for t in sorted(t for t in self.pending if t <= now):
            rows = self.pending.pop(t)
            self.entries.extend(rows)
            yield t, math.fsum(x["change"] for x in rows)

    def verify(self, cash):
        require(not self.pending)
        same(cash, 500 + math.fsum(x["change"] for x in self.entries))
