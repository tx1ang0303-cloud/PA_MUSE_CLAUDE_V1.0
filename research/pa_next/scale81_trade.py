"""One explicit partial sale and at most one funded, separately stopped add."""

from dataclasses import asdict

from retain76_trade import Retain
from scale81_size import SLIP, Ticket, permitted, propose, stress
from trend70_signals import snap
from verify_minute import require


class Position:
    def __init__(self, p, rule, tick, sizing):
        self.core = Retain(p, rule, tick, sizing)
        self.p = p
        self.lots, self.u, self.risk, self.nominal = sizing
        self.info = None
        self.snapshot = None
        self.choice = rule.choice
        self.enabled = "_" in self.choice
        self.early = self.choice.startswith("one")
        self.start = self.part = self.seen = self.pull = self.bars = 0
        self.partial = self.carry = self.peak = self.mark = self.cash = 0.0
        self.trim = self.tag = ""
        self.ticket = Ticket()
        self.prev = None
        self.opened = None

    def inspect(self, t, r, real):
        c = self.core
        end = t + c.rule.bar
        if t % 900 == 0:
            self.bars = 0
            self.opened = None
        if real:
            self.bars += 1
            d = c.d
            top, low = (r[2], r[3]) if d == 1 else (-r[3], -r[2])
            if self.opened is None:
                self.opened = (d * r[1], top, low, d * r[4])
            else:
                o, h, l, _ = self.opened
                self.opened = o, max(h, top), min(l, low), d * r[4]
        if end % 900:
            return
        if self.bars * c.rule.bar != 900 or end - 900 < self.part:
            self.prev = None
            self.pull = 0
            return
        prior = self.prev
        self.prev = self.opened
        if prior is None:
            return
        self.seen += 1
        o, h, l, close = self.opened
        fast = close > o and 2 * close >= h + l and close >= c.d * self.partial
        if fast and (self.choice.endswith("fast") or (self.pull and close > prior[1])):
            d = c.d
            line = snap(d * min(l, prior[2]) - d * c.tick, c.tick, -d)
            line = d * max(d * line, d * c.stop)
            if c.room(line):
                self.ticket = propose(c, self.info, self.partial, end, line, self.carry)
            return
        if close < prior[3] or l < prior[2]:
            self.pull = end

    def attempt(self, t, r, real):
        x, c = self.ticket, self.core
        d = c.d
        require(t == x.signal and self.snapshot is not None and not c.due)
        base, exposure, reserved, frozen = self.snapshot
        x.base, x.exposure, x.reserved = base, exposure, reserved
        if frozen:
            x.status = "paused"
        elif (
            exposure > base * 0.90 + 1e-8
            or reserved > base * 0.0125 + 1e-8
            or c.risk > base * 0.0025 + 1e-8
        ):
            x.status = "budget"
        elif not real:
            x.status = "missing"
        elif d * (r[1] - x.line) <= 0:
            x.status = "through"
        elif d * (r[1] - self.partial) < 0:
            x.status = "retraced"
        elif d * (r[1] - x.quote) > x.quote * SLIP + 1e-12:
            x.status = "chase"
        else:
            price = snap(r[1] * (1 + d * SLIP), c.tick, d)
            if (
                d * (price - x.limit) > 1e-10
                or d * (price - c.final) >= 0
                or price <= 0
            ):
                x.status = "limit"
                return
            failed = permitted(c, x, price, x.units, self.partial, self.carry)
            if failed:
                x.status = failed
                return
            bank, residual, cost = stress(
                c, price, x.units, self.partial, self.carry, x.line
            )
            x.actual_bank = bank
            x.adverse = residual - cost
            x.exposure_used = price * x.units + 0.5 * self.u * c.e
            x.opened = t
            x.price = price
            x.status = "filled"

    def leg_exit(self, t, r, real, old_stop, queued):
        c, x = self.core, self.ticket
        d = c.d
        stop = d * max(d * old_stop, d * x.line)
        slip = 1 - d * c.rule.slip / 10000
        if real and (queued or d * (r[1] - stop) <= 0):
            x.why = "open"
            x.out = r[1] * slip
        elif real and d * (r[3 if d == 1 else 2] - stop) <= 0:
            x.why = "line"
            x.out = stop * slip
        elif self.tag:
            x.why = "runner"
            x.out = c.x
        else:
            return
        x.exited = t + c.rule.bar

    def parts(self, price):
        c, x = self.core, self.ticket
        avg = (self.partial + price) * 0.5
        gross = self.u * c.d * (avg - c.e)
        fees = self.u * c.fee * (avg + c.e)
        if x.opened:
            fill = x.out if x.exited else price
            gross += c.d * x.units * (fill - x.price)
            fees += x.units * c.fee * (fill + x.price)
        return gross, fees, self.carry + x.carry

    def pnl(self, price):
        g, f, b = self.parts(price)
        return g - f - b

    def step(self, t, r, rate, last=False):
        c = self.core
        x = self.ticket
        d = c.d
        real = r is not None and r[5] > 0
        old_stop, queued = c.stop, c.due
        if self.part:
            self.carry += rate * d * c.last * 0.5 * self.u
        if x.opened and not x.exited:
            x.carry += rate * d * c.last * x.units
        if x.status == "proposed":
            self.attempt(t, r, real)
        c.step(t, r, rate, last)
        self.start, self.tag = c.start, c.tag
        if not self.start:
            return
        if not self.part:
            if self.early and c.be and c.trim != "defense":
                self.part = c.be
                self.partial = snap(c.e + d * c.R, c.tick, d)
                self.trim = "first"
                require(
                    real
                    and d * (r[2 if d == 1 else 3] - self.partial) >= -1e-9
                    and self.part == t + c.rule.bar
                )
            else:
                self.part, self.partial, self.trim = c.part, c.partial, c.trim
            self.carry = c.carry
        if x.opened and not x.exited:
            self.leg_exit(t, r, real, old_stop, queued)
        if self.trim != "first" and not x.opened:
            self.mark, self.cash, self.peak = c.mark, c.cash, c.high
        else:
            self.mark = self.pnl(c.x if self.tag else c.last)
            if self.tag:
                self.cash = self.mark
            if real and self.tag in ("", "time", "horizon"):
                self.peak = max(self.peak, self.pnl(r[2 if d == 1 else 3]))
            if self.tag:
                self.peak = max(self.peak, self.mark)
        if (
            self.enabled
            and self.trim in ("first", "take")
            and not self.tag
            and not c.due
            and not x.signal
        ):
            self.inspect(t, r, real)
        require(d * (c.stop - old_stop) >= 0)

    def ledger(self):
        c, x = self.core, self.ticket
        z = c.ledger()
        require(self.tag and not (x.opened and not x.exited))
        if self.trim == "first" or x.opened:
            gross, fees, funding = self.parts(c.x)
        else:
            gross, fees, funding = c.gross, c.paid, c.carry
        plus = 0.0
        if x.opened:
            plus = (
                x.units * (c.d * (x.out - x.price) - c.fee * (x.out + x.price))
                - x.carry
            )
            require(
                self.part < x.opened < x.exited <= c.end
                and x.adverse + 1e-9 >= x.actual_bank * 0.5
            )
        changed = (
            "trim",
            "part",
            "partial",
            "gross",
            "fees",
            "funding",
            "net",
            "peak",
            "back",
            "flip",
        )
        z.update({"core_" + k: z[k] for k in changed})
        for k in (
            "observed",
            "available",
            "weak_at",
            "observed_loss",
            "available_loss",
            "miss",
            "peak_after",
            "mark20",
        ):
            z["core_" + k] = z[k]
        z.update(
            trim=self.trim,
            part=self.part,
            partial=self.partial,
            gross=gross,
            fees=fees,
            funding=funding,
            net=self.cash,
            peak=self.peak,
            back=self.peak - self.cash if self.peak > 0 else 0.0,
            flip=int(self.peak > 1e-9 and self.cash < -1e-9),
            add_net=plus,
            early_net=self.cash - plus - c.cash,
            windows=self.seen,
            pull=self.pull,
        )
        z.update({"add_" + k: v for k, v in asdict(x).items()})
        return z
