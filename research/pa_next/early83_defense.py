"""Incremental protection only on already-filled early burst entries."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from channel82_wait import Waiting
from early83_signal import Position, check
from verify_minute import require
from wave71_book import run

EXTRA = ("half", "all", "second")


def validate():
    check()
    x = Path(__file__).with_name("early83_addendum.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(x.encode()).hexdigest()
        == "033a001222c29ca4b440c3cbe93811ed8872d8fa3a5a7197a2e314fe120a7ab6"
    )


@dataclass(frozen=True)
class Defense(Waiting):
    action: str = "half"

    def __post_init__(self):
        super().__post_init__()
        require(self.action in EXTRA and self.route == "either")


class Protected(Position):
    def __init__(self, p, rule, tick, sizing):
        super().__init__(p, rule, tick, sizing)
        self.failure_at = self.requested = self.ready_bars = 0
        self.initial_cut = False
        self.observation = p.t + (4 - p.hours) * 3600 if p.early else 0

    def reduce(self, t, x, reason):
        if self.requested and self.rule.action != "all" and reason == "defense":
            x = x * (1 - self.d * self.rule.slip / 10000)
        super().reduce(t, x, reason)

    def step(self, t, r, rate, last=False):
        real = r is not None and r[5] > 0
        if (
            self.requested
            and self.rule.action == "all"
            and real
            and self.d * (r[1] - self.stop) <= 0
        ):
            # Let the original adverse open handler book the stop first.
            self.due = 0
        super().step(t, r, rate, last)
        if not self.observation or not self.start or self.tag or self.requested:
            return
        end = t + self.rule.bar
        if end == self.observation:
            if not real or self.be or self.tp or self.due or self.trim:
                return
            if self.d * (r[4] - self.p.level) > 0 or self.mark >= 0:
                return
            self.failure_at = end
            self.initial_cut = bool(self.cut)
            if self.rule.action == "second" or (
                self.cut and self.rule.action == "half"
            ):
                return
        elif (
            self.rule.action == "second"
            and self.failure_at
            and not self.initial_cut
            and t >= self.failure_at
        ):
            if real:
                self.ready_bars += 1
            if end != self.failure_at + 900 or self.ready_bars * self.rule.bar != 900:
                return
            if (
                self.cut
                or self.trim
                or self.be
                or self.tp
                or self.due
                or self.mark >= 0
                or self.d * (r[4] - self.p.level) > 0
            ):
                return
        else:
            return
        self.requested = end
        if self.rule.action == "all":
            self.cut = False
            self.due = end
        else:
            self.cut = True

    def ledger(self):
        return dict(
            **super().ledger(),
            failure_at=self.failure_at,
            defend_at=self.requested,
            default_cut=int(self.initial_cut),
        )


def replay(ps, data, specs, rates, arm, lo, hi, kw):
    rule = Defense(
        route="either",
        action=arm,
        flags=frozenset((p.s, p.t) for p in ps if p.flag),
        **kw,
    )
    return run(ps, data, specs, rates, rule, lo, hi, trade_type=Protected)
