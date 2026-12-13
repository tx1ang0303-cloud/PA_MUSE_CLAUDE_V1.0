"""Precommit to a longer hold at hour 20, using only completed post-fill blocks."""

from dataclasses import dataclass, replace

from trend70_signals import snap
from verify_minute import require
from wave71_rank import DAY, FOUR
from wave71_trade import Rule, Trade

PRIMARY = ("base", "fail", "lock", "extend", "both")
# Peak is exploratory and was frozen after evaluating PRIMARY.
ARMS = PRIMARY + ("peak",)
EPS = 1e-9


@dataclass(frozen=True)
class Timer(Rule):
    timeout: int = DAY
    arm: str = "base"

    def __post_init__(self):
        require(self.arm in ARMS and self.early and self.replace and not self.fixed)
        require(self.timeout in (DAY, DAY * 3) and self.bar in (60, 900))
        require(self.timeout == DAY or self.arm in ("extend", "both", "peak"))


@dataclass
class Candle:
    open: float
    high: float
    low: float
    close: float

    def update(self, r, d):
        self.high = max(self.high, d * r[2 if d == 1 else 3])
        self.low = min(self.low, d * r[3 if d == 1 else 2])
        self.close = d * r[4]


def follows(first, last, trigger):
    return bool(
        first
        and last
        and last.high > first.high
        and last.low > first.low
        and last.close > last.open
        and last.close > trigger
        and last.close >= (last.high + last.low) / 2
    )


class Follow(Trade):
    def __init__(self, p, rule, tick, sizing):
        super().__init__(p, rule, tick, sizing)
        self.previous = self.block = None
        self.broken = False
        self.failure = self.scheduled = self.decision = self.active = self.extended = (
            self.due
        ) = 0
        self.gate = self.mark20 = self.level20 = self.peak_after = 0.0
        self.valid = self.trending = self.eligible = False

    def raise_stop(self, protect):
        prior = self.stop
        super().raise_stop(protect)
        if (
            self.active
            and self.d * (self.stop - prior) > 0
            and not self.room(self.stop)
        ):
            self.stop = prior
            self.trail -= 1
            self.due = self.clock + self.rule.bar

    def room(self, stop):
        return self.d * (self.last - stop) >= self.tick * (1 - 1e-7)

    def trigger(self, amount):
        d = self.d
        raw = (
            (d * self.e + (amount - self.cash) / self.q)
            / (d - self.fee)
            / (1 - d * self.rule.slip / 10000)
        )
        return snap(raw, self.tick, d)

    def on_close(self, end, first, last):
        d = self.d
        if (
            first
            and last
            and not self.failure
            and self.mark < 0
            and not (self.be or self.tp or self.trim or self.cut or self.active)
            and max(first.close, last.close) < d * self.p.level
        ):
            self.failure = end
            if self.rule.arm in ("fail", "both"):
                self.cut = True
                self.scheduled = end
        if end == self.start + 5 * FOUR:
            self.decision = end
            self.valid = bool(first and last)
            self.mark20 = self.mark
            self.level20 = self.stop
            self.trending = follows(first, last, d * self.p.entry)
            self.eligible = bool(
                self.trending
                and self.mark >= 0.5 * self.R * self.u
                and self.room(self.stop)
                and self.room(self.trigger(self.mark * 0.5))
            )
            if self.eligible and self.rule.arm in ("lock", "extend", "both", "peak"):
                self.active = end
                if self.rule.arm != "lock":
                    self.rule = replace(self.rule, timeout=DAY * 3)
                    self.extended = end
        if self.active and last and self.rule.arm != "peak":
            self.peak_after = max(self.peak_after, self.mark)
            self.gate = 0.5 * self.peak_after
            self.raise_stop(self.gate)

    def step(self, t, r, rate, last=False):
        self.clock = t
        prior = self.stop
        real = r is not None and r[5] > 0
        if self.due and real:
            require(t >= self.due and not self.tag and r[0] == t)
            self.carry += self.q * self.d * rate * self.last
            self.close(t, r[1] * (1 - self.d * self.rule.slip / 10000), "crossed")
            return
        super().step(t, r, rate, last)
        if (
            not self.start
            or self.tag
            or t + self.rule.bar > self.start + self.rule.timeout
        ):
            return
        if r is None:
            self.broken = True
        if real:
            if self.block is None:
                self.block = Candle(*(self.d * r[1],) * 4)
            self.block.update(r, self.d)
        end = t + self.rule.bar
        if (end - self.start) % FOUR == 0:
            current = self.block if not self.broken and real else None
            self.on_close(end, self.previous, current)
            self.previous = current
            self.block = None
            self.broken = False
        if self.active and real and self.rule.arm == "peak":
            self.peak_after = self.high
            self.gate = 0.5 * self.high
            self.raise_stop(self.gate + self.tick * self.q)
        require(self.d * (self.stop - prior) >= 0)

    def ledger(self):
        require(
            not self.extended or (self.active == self.extended == self.start + 5 * FOUR)
        )
        return {
            **super().ledger(),
            "price_risk": self.u * self.R,
            "failure": self.failure,
            "scheduled": self.scheduled,
            "decision": self.decision,
            "valid": int(self.valid),
            "trending": int(self.trending),
            "eligible": int(self.eligible),
            "mark20": self.mark20,
            "level20": self.level20,
            "active": self.active,
            "extended": self.extended,
            "due": self.due,
            "peak_after": self.peak_after,
            "gate": self.gate,
            "miss": max(0.0, self.gate - self.cash) if self.active else 0.0,
            "flip": int(self.high > EPS and self.cash < -EPS),
            "held_longer": int(self.end > self.start + DAY),
        }
