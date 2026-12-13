"""A single pending or open slot, advanced exclusively by successive 15m or 1m bars."""

from dataclasses import asdict, dataclass

from trend70_signals import snap
from verify_minute import require
from wave71_rank import DAY, FOUR


@dataclass(frozen=True)
class Rule:
    fee: int = 14
    slip: int = 0
    timeout: int = 7 * DAY
    fixed: bool = False
    early: bool = True
    replace: bool = True
    bar: int = 900
    delay: int = 0


class Trade:
    def __init__(self, p, rule, tick, sizing):
        self.p = p
        self.rule = rule
        self.tick = tick
        self.lots, self.u, self.risk, self.nominal = sizing
        self.stop = p.stop
        self.d = p.side
        self.fee = rule.fee / 10000
        self.q = 0.0
        self.tag = self.trim = ""
        self.start = self.tp = self.be = self.part = self.end = self.gaps = 0
        self.e = self.x = self.partial = self.carry = self.gross = self.paid = (
            self.high
        ) = self.mark = 0.0
        self.cut = False
        self.trail = 0
        self.last = None

    @property
    def cash(self):
        return self.gross - self.paid - self.carry

    def pnl(self, x):
        return self.cash + self.q * (self.d * (x - self.e) - self.fee * x)

    def sell(self, x, qty):
        require(0 < qty <= self.q)
        self.gross += self.d * qty * (x - self.e)
        self.paid += qty * x * self.fee
        self.q -= qty

    def close(self, t, x, tag):
        self.sell(x, self.q)
        self.end = t + self.rule.bar
        self.tag = tag
        self.x = x
        self.mark = self.cash
        self.high = max(self.mark, self.high)

    def reduce(self, t, x, reason):
        require(self.q == self.u and not self.trim)
        self.sell(x, self.u * 0.5)
        self.trim = reason
        self.partial = x
        self.part = t + self.rule.bar

    def raise_stop(self, protect):
        d = self.d
        # Solve net PnL after realized cash flows and planned exit costs.
        candidate = (
            (d * self.e + (protect - self.cash) / self.q)
            / (d - self.fee)
            / (1 - d * self.rule.slip / 10000)
        )
        candidate = snap(candidate, self.tick, d)
        if d * (candidate - self.stop) > 0:
            self.stop = candidate
            self.trail += 1
        require(d * (self.stop - self.p.stop) >= 0)

    def enter(self, t, o, up, dn):
        d = self.d
        p = self.p
        if d * (o - p.stop) <= 0:
            self.tag = "invalid"
            return
        if d * (up - p.entry) < 0:
            if d * (dn - p.stop) <= 0:
                self.tag = "invalid"
            return
        gap = max(0.0, d * (o - p.entry))
        if gap > p.entry * 0.0005 + 1e-12:
            self.tag = "chase"
            return
        self.start = t
        self.e = p.entry + d * gap
        self.q = self.u
        self.paid = self.e * self.q * self.fee
        self.R = d * (self.e - p.stop)
        self.first = snap(self.e + 2 * d * self.R, self.tick, d)
        self.final = snap(self.e + 4 * d * self.R, self.tick, d)

    def step(self, t, r, rate, last=False):
        # rate at bar open applies to the size carried into this bar only.
        require(not self.tag and self.p.t <= t)
        if self.start:
            self.carry += self.d * rate * self.q * self.last
        if r is None or r[5] <= 0:
            if r is None:
                self.gaps += 1
                if not self.start:
                    self.tag = "gap"
            if self.start:
                self.mark = self.pnl(self.last)
                if last:
                    self.close(t, self.last, "mark")
            return
        require(r[0] == t)
        o = r[1]
        d = self.d
        up, dn = (r[2], r[3]) if d == 1 else (r[3], r[2])
        if not self.start:
            self.enter(t, o, up, dn)
            if not self.start:
                return
        self.last = r[4]
        slip = 1 - d * self.rule.slip / 10000
        if d * (o - self.stop) <= 0:
            self.close(t, o * slip, "gap_stop")
            return
        if self.cut:
            self.reduce(t, o, "defense")
            self.cut = False
        if d * (dn - self.stop) <= 0:
            self.close(
                t, self.stop * slip, "protected" if self.be or self.tp else "stop"
            )
            return
        if not self.rule.fixed:
            if not self.be and self.rule.early and d * (up - self.e) >= self.R:
                self.be = t + self.rule.bar
            if not self.tp and d * (up - self.first) >= 0:
                self.tp = t + self.rule.bar
                if self.trim:
                    self.close(t, self.first, "recovery")
                    return
                self.reduce(t, self.first, "take")
        if d * (up - self.final) >= 0:
            self.close(t, self.final, "target")
            return
        self.high = max(self.high, self.pnl(up))
        if last or t + self.rule.bar >= self.start + self.rule.timeout:
            self.close(t, r[4], "horizon" if last else "time")
            return
        if self.tp or self.be:
            self.raise_stop(0.5 * self.high if self.tp else 0.0)
        elif (
            not self.rule.fixed
            and not self.trim
            and (t + self.rule.bar) % FOUR == 0
            and d * (r[4] - self.e) <= -0.5 * self.R
        ):
            self.cut = True
        self.mark = self.pnl(r[4])

    def ledger(self):
        require(self.start and self.tag and self.q == 0)
        return {
            **asdict(self.p),
            "lots": self.lots,
            "u": self.u,
            "risk": self.risk,
            "nominal": self.nominal,
            "start": self.start,
            "fill": self.e,
            "end": self.end,
            "exit": self.x,
            "tag": self.tag,
            "trim": self.trim,
            "partial": self.partial,
            "part": self.part,
            "tp": self.tp,
            "be": self.be,
            "floor": self.stop,
            "trail": self.trail,
            "gross": self.gross,
            "fees": self.paid,
            "funding": self.carry,
            "net": self.cash,
            "peak": self.high,
            "back": self.high - self.cash if self.high > 0 else 0.0,
            "gaps": self.gaps,
        }
