"""Separate, post-hoc test of recovery through the original 4h breakout."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from retest77_trade import Plan, Retest
from retest77_trade import check as main_check
from verify_minute import require

ARMS = ("guard", "single", "double", "combined")


def check():
    main_check()
    p = Path(__file__).with_name("retest77_addendum.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "70a190c5e4cbf4b7c03be9dbc784f3c61384cbbc3bf956133f66fb871eb37287"
    )


@dataclass(frozen=True)
class InsidePlan(Plan):
    threshold: int = 0

    def __post_init__(self):
        super().__post_init__()
        require(
            (self.threshold, self.choice)
            in ((0, "guard"), (1, "guard"), (2, "guard"), (2, "confirm"))
        )


def strategy(choice, **kw):
    require(choice in ARMS)
    return InsidePlan(
        choice="confirm" if choice == "combined" else "guard",
        threshold={"single": 1, "double": 2, "combined": 2, "guard": 0}[choice],
        **kw,
    )


class BreakTest(Retest):
    def __init__(self, *args):
        super().__init__(*args)
        self.count_in = self.once = self.twice = self.defend = self.executed = 0

    def observe_bar(self, end, real):
        super().observe_bar(end, real)
        if self.be or self.active or self.due or self.cut or self.trim:
            return
        if not self.previous_15 or self.previous_15[3] >= self.d * self.p.level:
            self.count_in = 0
            return
        self.count_in += 1
        if not self.once:
            self.once = end
        if self.count_in >= 2 and not self.twice:
            self.twice = end
        if self.count_in == self.rule.threshold:
            require(not self.defend and not self.request)
            self.cut = True
            self.defend = end

    def reduce(self, t, x, reason):
        if self.defend and reason == "defense":
            require(self.defend <= t and not self.request and not self.executed)
            self.executed = t + self.rule.bar
            x *= 1 - self.d * self.rule.slip / 10000
            reason = "inside"
        super().reduce(t, x, reason)

    def ledger(self):
        z = super().ledger()
        require(
            not self.executed
            or (self.trim == "inside" and self.executed == self.part and not self.bank)
        )
        return dict(
            z,
            once=self.once,
            twice=self.twice,
            defend=self.defend,
            executed=self.executed,
        )
