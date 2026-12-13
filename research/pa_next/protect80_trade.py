"""Closed-bar swing stops and partial exits at failed retests. Research only."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from retain76_trade import Policy, Retain
from retain76_trade import check as prior
from trend70_signals import snap
from verify_minute import require

ARMS = ("guard", "trail", "reject", "blend", "split", "inverse", "slow")


def check():
    prior()
    p = Path(__file__).with_name("protect80_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "46c0943a84915c7de0b6b7de53e4b5d8cc2aad5b1027e5ccc43b373fdd42ae69"
    )


@dataclass(frozen=True)
class Plan(Policy):
    policy: str = "guard"
    choice: str = "guard"

    def __post_init__(self):
        super().__post_init__()
        require(self.choice in ARMS and self.policy == "guard")


def select(choice, market):
    require(choice in ARMS and market in ("stock", "crypto"))
    if choice in ("split", "inverse"):
        return "trail" if (choice == "split") == (market == "crypto") else "reject"
    return "blend" if choice == "slow" else choice


def pattern(b):
    """Signed OHLC oldest first. End bar cannot define the reference high or low."""
    require(len(b) == 6)
    i = max(range(5), key=lambda j: (b[j][1], j))
    if i > 2:
        return None
    top = b[i][1]
    bottom = min(r[2] for r in b[i + 1 : 5])
    if bottom >= b[i][2] and not any(b[j][3] < b[j - 1][3] for j in range(i + 1, 5)):
        return None
    o, h, l, c = b[5]
    if c > max(o, top) and 2 * c >= h + l:
        return "trail", top, bottom
    if h >= top and c < min(o, top) and 2 * c <= h + l:
        return "reject", top, bottom
    return None


class Protect(Retain):
    def __init__(self, *args):
        super().__init__(*args)
        self.variant = select(self.rule.choice, self.p.m)
        self.span = 3600 if self.rule.choice == "slow" else 900
        self.frames = []
        self.partial_bar = None
        self.steps = 0
        self.revisions = []
        self.test_line = self.test_low = 0.0
        self.watch = 0
        self.state = ""
        self.hit_price = 0.0

    def reduce(self, t, x, reason):
        if self.request and reason == "defense":
            require(t >= self.request and not self.bank and not self.trim)
            self.bank = t + self.rule.bar
            x *= 1 - self.d * self.rule.slip / 10000
            reason = "harvest"
        super().reduce(t, x, reason)

    def accept(self, end, kind, top, low):
        if self.variant not in (kind, "blend"):
            return
        d = self.d
        if kind == "trail":
            # Round away from the swing. Check modeled P&L at the actual rounded stop.
            x = snap(d * low - d * self.tick, self.tick, -d)
            if x <= 0 or d * (x - self.stop) <= 0 or not self.room(x):
                return
            slip = 1 - d * self.rule.slip / 10000
            if self.pnl(x * slip) < 0:
                return
            self.revisions.append((end, x))
            self.stop = x
            self.trail += 1
        else:
            require(kind == "reject" and not self.request)
            self.request = end
            self.first_mark = self.mark
            self.first_high = self.observed
            self.cut = True
        if not self.watch:
            self.watch = end
            self.state = kind
            self.test_line = d * top
            self.test_low = d * low
            self.hit_price = self.last

    def update(self, t, r):
        if t % self.span == 0:
            self.steps = 0
            self.partial_bar = None
        if r is not None and r[5] > 0:
            d = self.d
            h, l = (r[2], r[3]) if d == 1 else (-r[3], -r[2])
            if self.partial_bar is None:
                self.partial_bar = d * r[1], h, l, d * r[4]
            else:
                o, a, b, _ = self.partial_bar
                self.partial_bar = o, max(a, h), min(b, l), d * r[4]
            self.steps += 1
        end = t + self.rule.bar
        if end % self.span:
            return
        if self.steps * self.rule.bar != self.span or end - self.span <= self.start:
            self.frames.clear()
            return
        self.frames.append(self.partial_bar)
        if len(self.frames) > 6:
            self.frames.pop(0)
        if len(self.frames) == 6 and self.mark > 0:
            decision = pattern(self.frames)
            if decision:
                self.accept(end, *decision)

    def step(self, t, r, rate, last=False):
        before = self.stop
        super().step(t, r, rate, last)
        if self.variant == "guard" or not self.start or self.tag:
            return
        if not (self.be or self.tp or self.cut or self.active or self.due or self.trim):
            self.update(t, r)
        require(self.d * (self.stop - before) >= 0)

    def ledger(self):
        result = super().ledger()
        require(not self.watch or self.start + 6 * self.span < self.watch < self.end)
        require(not self.request or self.watch and self.request >= self.watch)
        return dict(
            result,
            watch=self.watch,
            state=self.state,
            test_line=self.test_line,
            test_low=self.test_low,
            hit_price=self.hit_price,
            moves=len(self.revisions),
            revisions="|".join(f"{t}@{x}" for t, x in self.revisions),
        )
