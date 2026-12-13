"""Net close protection policies layered on PA71. Cash/trigger mechanics remain PA71."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from verify_minute import require
from wave71_rank import DAY
from wave71_trade import Rule, Trade

POLICIES = ("original", "stair", "even", "strict")
EPS = 1e-9


def check():
    text = Path(__file__).with_name("floor72_protocol.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(text.encode()).hexdigest()
        == "b08520019e23b991eca21fc4b4f8655ac40141b2e0d46fcea34fa88397321249"
    )


@dataclass(frozen=True)
class Protection(Rule):
    timeout: int = DAY
    policy: str = "original"

    def __post_init__(self):
        require(
            self.policy in POLICIES and self.timeout == DAY and self.bar in (60, 900)
        )
        require(not self.fixed and self.early and self.replace)


def fraction(policy, mark, risk, ticks):
    if policy == "original":
        return None
    if policy == "strict":
        return 0.5 if mark >= ticks * 2 else None
    if mark < risk * 0.5:
        return None
    if policy == "even":
        return 0.0
    if policy == "stair":
        return 0.5 if mark >= risk else 0.25
    raise ValueError(policy)


class Protected(Trade):
    def __init__(self, *args):
        super().__init__(*args)
        self.closed_peak = self.next_peak = self.first_open = self.requested = 0.0
        self.first_positive = self.confirmed = self.activated = self.raised = 0
        self.wait = False

    def observe_open(self, t, r, rate):
        if self.start and self.wait:
            # Counterfactual market liquidation at this open after funding but before
            # any current-bar order. Never fed back into the strategy.
            x = r[1] * (1 - self.d * self.rule.slip / 10000)
            possible = self.pnl(x) - self.q * self.d * rate * self.last
            self.next_peak = max(self.next_peak, possible)
            if not self.confirmed:
                self.confirmed = t
                self.first_open = possible
            self.wait = False

    def step(self, t, r, rate, last=False):
        real = r is not None and r[5] > 0
        prior = self.stop
        if real:
            self.observe_open(t, r, rate)
        super().step(t, r, rate, last)
        if not self.start or self.tag or not real:
            return
        self.closed_peak = max(self.closed_peak, self.mark)
        if self.mark > EPS:
            self.wait = True
            if not self.first_positive:
                self.first_positive = t + self.rule.bar
        k = fraction(
            self.rule.policy, self.closed_peak, self.R * self.u, self.q * self.tick
        )
        if (
            self.rule.policy == "strict"
            and not self.activated
            and self.mark < self.q * self.tick * 2
        ):
            k = None
        if k is not None:
            if not self.activated:
                self.activated = t + self.rule.bar
            old = self.stop
            self.requested = max(self.requested, k * self.closed_peak)
            self.raise_stop(self.requested)
            if self.d * (self.stop - old) > 0:
                self.raised += 1
            require(
                self.pnl(self.stop * (1 - self.d * self.rule.slip / 10000)) + EPS
                >= self.requested
            )
        require(self.d * (self.stop - prior) >= 0)

    def ledger(self):
        row = super().ledger()
        loss = self.cash < -EPS
        return dict(
            **row,
            initial=self.u * self.R,
            closed_peak=self.closed_peak,
            post_open=self.next_peak,
            first_open=self.first_open,
            positive_at=self.first_positive,
            first_quote=self.confirmed,
            active_at=self.activated,
            requested=self.requested,
            raised=self.raised,
            flip=int(self.high > EPS and loss),
            close_flip=int(self.closed_peak > EPS and loss),
            accessible_flip=int(self.next_peak > EPS and loss),
            active_loss=int(self.activated and loss),
            shortfall=max(0.0, self.requested - self.cash) if self.activated else 0.0,
            close_back=max(0.0, self.closed_peak - self.cash)
            if self.closed_peak > EPS
            else 0.0,
        )
