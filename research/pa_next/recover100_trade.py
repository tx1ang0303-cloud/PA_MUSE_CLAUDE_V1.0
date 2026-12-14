"""Research positions. Price-limited exits on a rebound after two failed 4h closes."""

import json
from hashlib import sha256
from pathlib import Path

from edge93_signal import Trade
from slots99_book import check as previous
from trend70_signals import snap
from verify_minute import require
from wave71_rank import FOUR

ARMS = ("base", "half", "whole", "defense", "combined", "late", "any")


def check():
    previous()
    require(
        sha256(
            Path(__file__)
            .with_name("recover100_protocol.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "1db78ce4c78748eb4c53f671ea361800ef1239cd92e9e5c6fd559478eb083a3d"
    )


def decide(style, age, seen, under, trim):
    require(style in ARMS)
    if style == "base" or age < (5 if style == "late" else 3) * FOUR or age >= 6 * FOUR:
        return ""
    if under < 2 or (not seen and style != "any"):
        return ""
    if trim:
        return "rest" if trim == "defense" and style in ("defense", "combined") else ""
    if style == "defense":
        return ""
    return "whole" if style == "whole" else "half"


class Rebound(Trade):
    def __init__(self, *args, style, **kwargs):
        super().__init__(*args, **kwargs)
        self.style = style
        self.seen = 0
        self.under = 0
        self.order = None
        self.offers = []
        self.hit = 0
        self.action = ""
        self.level_paid = 0.0
        self.ties = 0

    def post(self, at):
        h = self.h
        if self.tag or self.hit or h.be or h.cut or h.active or h.due or self.mark >= 0:
            return
        act = decide(self.style, at - self.start, self.seen, self.under, self.reason)
        if not act:
            return
        require(self.fraction > 0 and self.fraction * self.u == h.q)
        q = self.fraction * self.u
        money = self.u * h.e * 0.0005
        ask = snap(
            (self.d * h.e + (money - self.cash) / q) / (self.d - self.fee),
            self.tick,
            self.d,
        )
        if (
            ask <= 0
            or self.d * (ask - h.last) < self.tick * 0.99999
            or self.d * (h.first - ask) < self.tick * 0.99999
        ):
            return
        require(self.net(ask) >= money - 1e-8)
        self.order = (at, act, ask)
        self.offers.append([int(at), act, ask])

    def action_at(self, t, r):
        h = self.h
        if not self.order or h.cut or h.due or h.active or h.be:
            return ""
        at, act, price = self.order
        require(at <= t < at + FOUR)
        if r is None or r[5] <= 0:
            return ""
        hi, lo = (r[2], r[3]) if self.d > 0 else (r[3], r[2])
        if self.d * (hi - price) < self.tick * 0.99999:
            return ""
        if self.d * (lo - h.stop) <= 0:
            self.ties += 1
            return ""
        return act

    def settle(self, t, x, rate):
        h = self.h
        require(self.fraction * self.u == h.q and self.start and not self.tag)
        funding = self.d * rate * h.last * h.q
        self.carry += funding
        h.carry += funding
        h.close(t, x, "recovery")
        self.sell(x, self.fraction)
        self.mark = self.cash
        self.peak = max(self.mark, self.peak)
        require(abs(h.cash - self.cash) < 1e-8)

    def step(self, t, r, rate, last=False):
        h = self.h
        at = t + h.rule.bar
        act = self.action_at(t, r)
        old = h.stop
        if act:
            price = self.order[2]
            self.order = None
            self.hit = at
            self.action = act
            self.level_paid = price
            if act != "half":
                self.settle(t, price, rate)
                return
            # Reuse the two-leg simulator's resting-limit path and paid half floor.
            require(not self.part and not self.first and self.arm == "brake")
            self.first = price
            super().step(t, r, rate, last)
            self.first = 0.0
            require(self.reason == "pivot" and self.part == at and self.price == price)
        else:
            super().step(t, r, rate, last)
        require(self.d * (h.stop - old) >= -1e-8)
        if self.hit or self.tag or not self.start or self.style == "base":
            return
        if self.order and (
            h.cut or h.due or h.active or h.be or at >= self.order[0] + FOUR
        ):
            self.order = None
        if h.be or h.active or (self.part and self.reason != "defense"):
            return
        valid = r is not None and r[5] > 0
        if valid and not at % 900 and self.mark > 1e-8 and not self.seen:
            self.seen = at
        if (at - self.start) % FOUR:
            return
        self.under = self.under + 1 if valid and self.d * (h.last - h.e) < 0 else 0
        if valid:
            self.post(at)

    def ledger(self):
        z = super().ledger()
        if self.action == "half":
            require(z["trim"] == "pivot")
            z["trim"] = "rebound"
        return dict(
            **z,
            quotes=json.dumps(self.offers, separators=(",", ":")),
            executed=self.hit,
            rebound_px=self.level_paid,
            action=self.action,
            ties=self.ties,
        )
