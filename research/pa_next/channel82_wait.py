"""PA82 secondary study. First-touch observation with the original slot reserved."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from channel82_signal import check
from retain76_trade import Policy, Retain
from verify_minute import require

ARMS = ("guard", "held", "retry", "either", "universal")


def confirm():
    check()
    data = Path(__file__).with_name("channel82_addendum.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(data.encode()).hexdigest()
        == "409db48335df1f96d48d04d87ad48b250527d4379c7807cf4e84805740327d4b"
    )


@dataclass(frozen=True)
class Waiting(Policy):
    policy: str = "guard"
    route: str = "guard"
    flags: frozenset = frozenset()

    def __post_init__(self):
        super().__post_init__()
        require(self.policy == "guard" and self.route in ARMS)


class Position(Retain):
    def __init__(self, p, rule, tick, sizing):
        super().__init__(p, rule, tick, sizing)
        watch = rule.route == "universal" or (p.s, p.t) in rule.flags
        self.phase = "watch" if watch and rule.route != "guard" else "direct"
        self.touch = self.confirmed = 0
        self.test_close = 0.0
        self.intrabar = False

    def observe_touch(self, t, r):
        d = self.d
        if r is None:
            self.tag = "gap"
            return
        if r[5] > 0:
            o, up, dn = r[1], r[2 if d > 0 else 3], r[3 if d > 0 else 2]
            if d * (dn - self.p.stop) <= 0:
                self.tag = "invalid"
                return
            if not self.touch:
                if d * (up - self.p.entry) < 0:
                    return
                if d * (o - self.p.entry) > self.p.entry * 0.0005:
                    self.tag = "chase"
                    return
                self.touch = t
            self.test_close = r[4]
        end = t + self.rule.bar
        if not self.touch or end % 900:
            return
        self.confirmed = end
        held = d * (self.test_close - self.p.entry) > 0
        if held and self.rule.route != "retry":
            self.phase = "limit"
        elif not held and self.rule.route in ("either", "retry"):
            self.phase = "retry"
        else:
            self.tag = "filtered"

    def enter(self, t, o, up, dn):
        if self.phase == "limit":
            # Trade.step applies carry to previously filled positions only.
            e = self.p.entry
            super().enter(t, e, e, e)
            require(self.start == t)
            return
        super().enter(t, o, up, dn)

    def step(self, t, r, rate, last=False):
        if self.phase == "watch":
            self.observe_touch(t, r)
            return
        if self.phase == "limit" and not self.start and r is not None and r[5] > 0:
            d = self.d
            e = self.p.entry
            through = d * e - self.tick
            up, dn = (2, 3) if d > 0 else (3, 2)
            if d * r[dn] > through + 1e-7 * self.tick:
                return
            require(t >= self.confirmed and self.confirmed > self.touch)
            # Book limit even when open gapped through stop. Trade.step then stops at open.
            self.intrabar = d * r[1] > through + 1e-7 * self.tick
            if self.intrabar:
                r = r.copy()
                r[1] = e
                r[up] = d * max(d * e, d * r[4])
        super().step(t, r, rate, last)

    def ledger(self):
        return dict(
            **super().ledger(),
            phase=self.phase,
            touch=self.touch,
            confirmed=self.confirmed,
            test_close=self.test_close,
            intrabar=int(self.intrabar),
        )
