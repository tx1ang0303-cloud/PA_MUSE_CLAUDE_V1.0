"""One completed bar to distinguish a pullback from adverse follow-through."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from follow73_trade import Follow
from retain76_trade import BAR, Retain, weak
from retain76_trade import Policy as Engine
from retain76_trade import check as prior
from verify_minute import require

ARMS = ("guard", "half", "wait", "confirm", "runner")
DEFERRED = ("wait", "confirm")


def check():
    prior()
    p = Path(__file__).with_name("retest77_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "42f7fd0d5169f9a83009a123c8c61b866450d26fa29e2bbed0466254a752e8cb"
    )


@dataclass(frozen=True)
class Plan(Engine):
    policy: str = "guard"
    choice: str = "guard"

    def __post_init__(self):
        super().__post_init__()
        require(self.policy == "guard" and self.choice in ARMS)


class Retest(Retain):
    def __init__(self, *args):
        super().__init__(*args)
        self.watch = self.followed = self.next_at = 0
        self.next_net = self.watch_net = self.watch_peak = self.watch_carry = (
            self.watch_fees
        ) = 0.0
        self.line_room = self.entry_room = self.next_room = 0.0
        self.touched = self.next_touch = 0
        self.state = "none"

    def reduce(self, t, x, reason):
        if reason == "defense" and self.request:
            require(t >= self.request and not self.bank)
            self.bank = t + self.rule.bar
            x *= 1 - self.d * self.rule.slip / 10000
            reason = "harvest"
        super().reduce(t, x, reason)

    def order_half(self, end, high):
        require(not self.request and not self.cut and not self.trim and self.mark > 0)
        self.request = end
        self.first_mark = self.mark
        self.first_high = high
        self.cut = True

    def protect(self, end):
        if not self.wanted_at:
            self.wanted_at = end
            self.wanted = 0.0
            self.after_half = self.mark
        self.apply_floor()

    def observe_bar(self, end, real):
        earlier = self.observed
        previous = self.previous_15
        super().observe_bar(end, real)
        cur = self.previous_15
        blocked = self.be or self.active or self.cut or self.trim or self.due
        kind = self.rule.choice
        line = self.d * self.p.level
        if self.watch:
            # The single next candle cannot be replaced by a later one.
            if end != self.watch + BAR:
                return
            if not cur:
                self.state = "missing"
                return
            self.next_at = end
            self.next_net = self.mark
            self.next_room = (cur[3] - line) / self.R
            self.next_touch = int(cur[2] <= line)
            self.followed = int(weak(previous, cur))
            if (
                kind == "runner"
                and self.bank
                and self.followed
                and not (self.be or self.active or self.due)
            ):
                self.protect(end)
            if blocked:
                self.state = "managed"
            elif self.mark <= 0:
                self.state = "nonpositive"
            else:
                self.state = "confirmed" if self.followed else "unconfirmed"
                if kind == "wait" or (kind == "confirm" and self.followed):
                    self.order_half(end, earlier)
            return
        if (
            blocked
            or not weak(previous, cur)
            or self.mark <= 0
            or earlier < 0.50 * self.R * self.u
        ):
            return
        self.watch = end
        self.watch_net = self.mark
        self.watch_peak = earlier
        self.watch_carry = self.carry
        self.watch_fees = self.paid
        self.entry_room = (cur[3] - self.d * self.e) / self.R
        self.line_room = (cur[3] - line) / self.R
        self.touched = int(cur[2] <= line)
        self.state = "terminal"
        if kind in ("half", "runner"):
            self.order_half(end, earlier)

    def step(self, t, r, rate, last=False):
        real = r is not None and r[5] > 0
        if real and self.ready > 0:
            x = r[1] * (1 - self.d * self.rule.slip / 10000)
            profit = self.pnl(x) - self.d * rate * self.q * self.last
            self.available = max(self.available, min(profit, self.ready))
            self.ready = 0.0
        prior_stop = self.stop
        Follow.step(self, t, r, rate, last)
        if not self.start or self.tag:
            return
        if self.bank and real and (self.rule.choice != "runner" or self.wanted_at):
            self.protect(t + self.rule.bar)
        self.candle(t, r, real)
        require(self.d * (self.stop - prior_stop) >= 0)

    def ledger(self):
        z = super().ledger()
        if self.request:
            delayed = self.rule.choice in DEFERRED
            require(self.watch and self.request == self.watch + BAR * int(delayed))
            if delayed:
                require(self.state in ("confirmed", "unconfirmed"))
            if self.rule.choice == "confirm":
                require(self.followed)
        if self.rule.choice == "runner" and self.wanted_at:
            require(self.followed and self.wanted_at == self.next_at)
        return dict(
            z,
            **{
                k: getattr(self, k)
                for k in (
                    "watch",
                    "state",
                    "watch_net",
                    "watch_peak",
                    "watch_carry",
                    "watch_fees",
                    "entry_room",
                    "line_room",
                    "touched",
                    "next_at",
                    "next_net",
                    "next_room",
                    "next_touch",
                    "followed",
                )
            },
        )
