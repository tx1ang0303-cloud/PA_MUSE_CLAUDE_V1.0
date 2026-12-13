"""Bar-close confirmation for existing system plans. Never modifies the order price."""

from dataclasses import dataclass

import numpy as np

from admit import CAP, CheckCapacity
from allocation import SplitPlan, money, quality
from liquid_study import limit
from verify_minute import require

BASE = ("focus", "delay", "confirm", "follow", "recover", "either")
EXTRA = {
    kind + suffix: (source, kind)
    for kind in ("flat", "trail")
    for suffix, source in (("F", "focus"), ("C", "confirm"), ("E", "either"))
}
POLICIES = (*BASE, *EXTRA)
# trailC is a post-hoc conversion diagnostic, not an extra primary policy.
ARRIVALS = ("focus", "confirm", "either", "flatE", "trailE", "trailC")


@dataclass(frozen=True)
class Decision:
    probe: int
    arm: int
    hit: int
    reason: str
    cap: float


class Gate:
    def __init__(self, p, mode, prior, *, owner):
        if (
            owner != "system"
            or type(p) is not SplitPlan
            or not p.gate
            or not quality(p)
            or mode not in POLICIES
            or prior.shape != (15, 6)
        ):
            raise ValueError("invalid system confirmation")
        self.p = p
        self.mode = EXTRA.get(mode, (mode, None))[0]
        self.t = p.end
        self.probe = self.arm = 0
        self.close = None
        self.terminal = False
        self.bar = []
        for j, r in enumerate(prior):
            self.append(r, self.t - 900 + 60 * j)
        self.capacity = limit(np.asarray(self.bar), self.t)
        require(self.capacity >= CAP)
        if self.mode == "focus":
            self.arm = p.end

    def append(self, r, t):
        require(
            len(r) == 6
            and r[0] == t
            and np.isfinite(r).all()
            and 0 < r[3] <= min(r[1], r[4]) <= max(r[1], r[4]) <= r[2]
            and r[5] >= 0
        )
        self.bar.append(tuple(r))

    def finish(self, reason, hit=0):
        self.terminal = True
        return Decision(self.probe, self.arm, hit, reason, self.capacity)

    def consume(self, r):
        if self.terminal or self.t >= self.p.expiry:
            raise ValueError("terminal signal")
        self.append(r, self.t)
        t = self.t
        self.t += 60
        p, d = self.p, self.p.side
        _, _, hi, lo, c, v = r
        fav, adv = (hi, lo) if d == 1 else (lo, hi)
        crossed = v > 0 and d * (fav - p.entry) >= 0
        if crossed and not self.probe:
            self.probe = t
            self.close = c
        if self.arm and crossed:
            return self.finish("trigger", t)
        if self.mode != "focus" and v > 0 and d * (adv - p.stop) <= 0:
            return self.finish("broken")
        if self.probe and not self.arm:
            if v > 0 and d * (fav - p.partial) >= 0:
                return self.finish("spent")
            beyond = v > 0 and d * (c - p.entry) > 0
            good = beyond and d * (2 * money(c) - money(hi) - money(lo)) >= 0
            if self.mode == "delay":
                ok = True
            elif self.mode == "confirm":
                if not beyond:
                    return self.finish("weak")
                ok = True
            elif self.mode == "follow":
                if t == self.probe:
                    if not beyond:
                        return self.finish("weak")
                    ok = False
                else:
                    if not good or d * (c - self.close) <= 0:
                        return self.finish("stall")
                    ok = True
            elif self.mode == "recover":
                if t == self.probe and beyond:
                    return self.finish("not_failed")
                ok = good
            else:
                ok = good
            if ok:
                if self.t >= p.expiry:
                    return self.finish("too_late")
                self.capacity = min(self.capacity, limit(np.asarray(self.bar), self.t))
                if self.capacity < CAP:
                    return self.finish("capacity")
                self.arm = self.t
        if self.t == p.expiry:
            return self.finish("expired")
        return None


def decide(p, mode, bars, *, owner):
    require(bars.shape == (30, 6))
    gate = Gate(p, mode, bars[:15], owner=owner)
    for r in bars[15:]:
        result = gate.consume(r)
        if result is not None:
            return result
    raise ValueError("pending history incomplete")


def lock_clock(original):
    from dataclasses import replace

    return {
        k: replace(z, hit=min((v for v in (z.hit, z.adverse) if v), default=0))
        for k, z in original.items()
    }


class ProbeDelay(CheckCapacity):
    """A closed invalidation or the first raw touch ends replaceability."""

    def read(self, p, at):
        touched, cap = super().read(p, at)
        if touched:
            return True, 0.0
        b = self.windows[p.key]
        z = b[(b[:, 0] >= p.end) & (b[:, 0] < at) & (b[:, 5] > 0)]
        if np.any(z[:, 3] <= p.stop if p.side == 1 else z[:, 2] >= p.stop):
            return True, 0.0
        return False, cap
