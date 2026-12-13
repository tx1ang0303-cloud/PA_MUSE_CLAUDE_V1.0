"""New decisions at completed 15-minute closes, with next-print execution."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from follow73_trade import Follow, Timer
from verify_minute import require
from wave71_trade import Trade

BAR = 900
ARMS = ("base", "guard", "stair", "turn", "half")
CONTROLS = ("base", "guard", "half")
EPS = 1e-9


def check():
    p = Path(__file__).with_name("retain76_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "6a212ddfca666138ac15deef4f7b694468119dde9eab210d040e753b38a8d356"
    )


@dataclass(frozen=True)
class Policy(Timer):
    arm: str = "extend"
    policy: str = "base"

    def __post_init__(self):
        super().__post_init__()
        require(self.arm == "extend" and self.policy in ARMS)


def floor_for(mark, r):
    if mark >= 0.75 * r:
        return 0.25 * r
    if mark >= 0.50 * r:
        return 0.0
    if mark >= 0.25 * r:
        return -0.50 * r
    return None


def weak(previous, current):
    if previous is None or current is None:
        return False
    o, h, l, c = current
    return bool(c < previous[2] and c < o and c <= (h + l) / 2)


class Retain(Follow):
    def __init__(self, *args):
        super().__init__(*args)
        self.observed = self.available = 0.0
        self.ready = 0.0
        self.opened = self.previous_15 = None
        self.bars = 0
        self.raised_at = self.request = self.bank = self.cross = self.weak_at = 0
        self.wanted = None
        self.wanted_at = 0
        self.first_mark = self.first_high = self.after_half = 0.0
        self.overlay = False

    def raise_stop(self, protect):
        before = self.stop
        if self.rule.policy == "base":
            super().raise_stop(protect)
        else:
            Trade.raise_stop(self, protect)
            if self.d * (self.stop - before) > 0 and not self.room(self.stop):
                self.stop = before
                self.trail -= 1
                self.due = self.clock + self.rule.bar
        if self.due and not self.cross:
            self.cross = self.clock + self.rule.bar
        if self.overlay and not self.raised_at and self.d * (self.stop - before) > 0:
            self.raised_at = self.clock + self.rule.bar
        require(self.d * (self.stop - before) >= 0)

    def reduce(self, t, x, reason):
        if self.rule.policy == "half" and self.request and reason == "defense":
            require(t >= self.request and not self.bank)
            self.bank = t + self.rule.bar
            x *= 1 - self.d * self.rule.slip / 10000
            reason = "harvest"
        super().reduce(t, x, reason)

    def candle(self, t, r, real):
        # Exclude the entry interval from pattern recognition. An order
        # triggered intrabar cannot use a pre-entry extremum as confirmation.
        end = t + self.rule.bar
        d = self.d
        if t % BAR == 0:
            self.bars = 0
            self.opened = None
        if r is not None:
            self.bars += 1
        if real:
            h = d * r[2 if d > 0 else 3]
            l = d * r[3 if d > 0 else 2]
            if self.opened is None:
                self.opened = (d * r[1], h, l, d * r[4])
            else:
                o, hh, ll, _ = self.opened
                self.opened = (o, max(h, hh), min(l, ll), d * r[4])
        if end % BAR:
            return
        self.observe_bar(end, real)

    def observe_bar(self, end, real):
        whole = self.bars * self.rule.bar == BAR and real
        cur = self.opened if whole and end - BAR > self.start else None
        reversal = weak(self.previous_15, cur)
        self.previous_15 = cur
        if not whole:
            return
        earlier = self.observed
        self.observed = max(earlier, self.mark)
        self.ready = max(0.0, self.mark)
        risk = self.R * self.u
        if self.be or self.trim or self.cut or self.active or self.due:
            return
        kind = self.rule.policy
        if reversal and self.mark > 0 and earlier >= 0.25 * risk and not self.weak_at:
            self.weak_at = end
        if kind == "stair":
            self.request_floor(end, self.observed, risk)
        elif reversal and self.mark > 0:
            if kind == "turn":
                self.request_floor(end, earlier, risk)
            elif kind == "half" and earlier >= 0.5 * risk:
                self.request = end
                self.first_mark = self.mark
                self.first_high = earlier
                self.cut = True
        if not self.be and self.wanted is not None:
            self.apply_floor()

    def request_floor(self, end, peak, risk):
        target = floor_for(peak, risk)
        if target is not None and (self.wanted is None or target > self.wanted):
            if not self.request:
                self.request = end
                self.first_mark = self.mark
                self.first_high = peak
            self.wanted_at = end
            self.wanted = target

    def apply_floor(self):
        self.overlay = True
        self.raise_stop(self.wanted)
        self.overlay = False

    def step(self, t, r, rate, last=False):
        real = r is not None and r[5] > 0
        if real and self.ready > 0:
            x = r[1] * (1 - self.d * self.rule.slip / 10000)
            profit = self.pnl(x) - self.d * rate * self.q * self.last
            self.available = max(self.available, min(profit, self.ready))
            self.ready = 0.0
        prior = self.stop
        super().step(t, r, rate, last)
        if not self.start or self.tag:
            return
        if self.bank and real:
            if not self.wanted_at:
                self.wanted_at = t + self.rule.bar
                self.wanted = 0.0
                self.after_half = self.mark
            self.apply_floor()
        if self.rule.bar == BAR:
            if real:
                d = self.d
                self.opened = (
                    d * r[1],
                    d * r[2 if d > 0 else 3],
                    d * r[3 if d > 0 else 2],
                    d * r[4],
                )
            else:
                self.opened = None
            self.bars = int(r is not None)
            self.observe_bar(t + BAR, real)
        else:
            self.candle(t, r, real)
        require(self.d * (self.stop - prior) >= 0)

    def ledger(self):
        z = super().ledger()
        require(self.available <= self.observed + EPS)
        require(
            not self.bank
            or self.trim == "harvest"
            and self.bank == self.part
            and self.request < self.part
        )
        return {
            **z,
            "observed": self.observed,
            "available": self.available,
            "weak_at": self.weak_at,
            "request": self.request,
            "first_mark": self.first_mark,
            "first_high": self.first_high,
            "bank": self.bank,
            "after_half": self.after_half,
            "raised_at": self.raised_at,
            "cross": self.cross,
            "wanted": "" if self.wanted is None else self.wanted,
            "wanted_at": self.wanted_at,
            "below": int(self.wanted is not None and self.cash < self.wanted - EPS),
            "observed_loss": int(self.observed > EPS and self.cash < -EPS),
            "available_loss": int(self.available > EPS and self.cash < -EPS),
        }
