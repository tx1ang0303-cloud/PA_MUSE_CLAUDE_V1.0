"""Timing of half exits on an already failed retest. Exploratory."""

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

from failure85_signal import Handling, Position, check
from verify_minute import require
from wave71_book import run
from wave71_rank import FOUR

TIMED = ("elapsed", "block", "both", "late")
ARMS = ("guard", "clock", "half", *TIMED)


def validate():
    check()
    a = Path(__file__).with_name("failure85_addendum.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(a.encode()).hexdigest()
        == "aca3d60ab41fb8221fb8a9bcecd3e54efc2c10954576cff67fd5872f1fcde3ec"
    )


def admit(arm, start, end):
    early = end - start <= 7200
    same = end // FOUR == start // FOUR
    return {"elapsed": early, "block": same, "both": early and same, "late": not early}[
        arm
    ]


@dataclass(frozen=True)
class Timed(Handling):
    timing: str = "elapsed"

    def __post_init__(self):
        super().__post_init__()
        require(self.timing in TIMED and self.variant == "half")


class Filtered(Position):
    def step(self, t, r, rate, last=False):
        end = t + self.rule.bar
        if (
            self.start
            and not self.alert
            and self.rule.alerts
            and (self.p.s, self.p.t, end) in self.rule.alerts
        ) and not admit(self.rule.timing, self.start, end):
            self.rule = replace(self.rule, alerts={})
        super().step(t, r, rate, last)


def simulate(ps, alerts, data, specs, rates, arm, lo, hi, kw):
    flags = frozenset((p.s, p.t) for p in ps if p.flag)
    rule = Timed(
        route="either", flags=flags, variant="half", timing=arm, alerts=alerts, **kw
    )
    return run(ps, data, specs, rates, rule, lo, hi, trade_type=Filtered)
