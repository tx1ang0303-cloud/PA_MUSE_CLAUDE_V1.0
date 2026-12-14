"""One controlled press before any protective partial. The core path stays causal."""

from boost92_size import ARMS, Ticket, attempt, proposal
from tranche90_extra import Protected
from verify_minute import require
from wave71_audit import close


class Position:
    def __init__(self, p, rule, tick, sizing, *, arm, specs):
        require(arm in ARMS)
        self.p, self.arm, self.info = p, arm, specs[p.s]
        self.c = Protected(
            p, rule, tick, sizing, kind="brake_bank", levels=None, specs=specs
        )
        self.risk = self.c.risk
        self.mark = self.peak = self.shadow = 0.0
        self.leg = Ticket()
        self.share = 0.25 if arm == "lite" else 0.5
        self.rows = []
        self.prev = None
        self.pull = 0
        self.tested = self.blocked = 0

    @property
    def tag(self):
        return self.c.tag

    @property
    def start(self):
        return self.c.start

    @property
    def cash(self):
        return self.c.cash + self.leg.cash

    @property
    def nominal(self):
        x = self.leg
        return self.c.nominal + (x.units * x.entry if not x.end else 0.0)

    def inspect(self, t, r):
        c = self.c
        h = c.h
        if (
            self.arm == "bank"
            or self.leg.status != "waiting"
            or c.tag
            or c.part
            or not c.start
        ):
            return
        end = t + h.rule.bar
        if t % 900 == 0:
            self.rows.clear()
        if r is not None and r[5] > 0:
            self.rows.append(r)
        if end % 900:
            return
        if len(self.rows) * h.rule.bar != 900 or end - 900 <= c.start:
            self.prev = None
            self.pull = 0
            return
        d = c.d
        high = max(d * b[2 if d > 0 else 3] for b in self.rows)
        low = min(d * b[3 if d > 0 else 2] for b in self.rows)
        o, cl = d * self.rows[0][1], d * r[4]
        old = self.prev
        self.prev = (high, low, cl)
        if not h.be or h.due or h.cut:
            return
        ok = self.arm != "resume" or (old and self.pull and cl > old[0])
        if old and (low < old[1] or cl < old[2]):
            self.pull = end
        if not (
            ok
            and c.halfstop
            and cl > o
            and cl * 2 >= high + low
            and cl - d * h.e >= h.R
            and cl < d * h.first
            and cl > d * c.halfstop
            and c.mark > 0
        ):
            return
        self.tested += 1
        x = proposal(c, self.info, end, self.share)
        if x is not None:
            self.leg = x
        else:
            self.blocked += 1

    def step(self, t, r, rate, last=False):
        c, x = self.c, self.leg
        h, d = c.h, c.d
        real = r is not None and r[5] > 0
        if x.status == "request":
            x.status = attempt(c, self.info, x, t, r, rate, self.share)
        elif x.units and not x.end:
            x.carry += d * x.units * rate * h.last
        c.step(t, r, rate, last)
        if not c.start:
            return
        self.mark = c.mark
        if not x.units:
            self.shadow = self.peak = c.peak
            self.inspect(t, r)
            return
        stamp = t + h.rule.bar
        if not x.end and (c.part or c.tag):
            x.end = stamp
            x.exit = c.price if c.part else h.x
            require(not c.part or c.part == stamp)
            x.gross = d * (x.exit - x.entry) * x.units
            x.fees += x.exit * x.units * c.fee

        def pnl(px):
            return (
                x.cash
                if x.end
                else x.cash + (d * (px - x.entry) - c.fee * px) * x.units
            )

        self.mark += pnl(h.last)
        if real and h.tag not in (
            "crossed",
            "gap_stop",
            "stop",
            "protected",
            "mark",
            "target",
            "recovery",
        ):
            up = r[2 if d == 1 else 3]
            rem = (0.5 if c.part else 1.0) * c.u
            top = c.net(up) if not c.tag else c.cash + rem * (up - h.x) * (d - c.fee)
            self.shadow = max(self.shadow, top)
            # If the add exits at timeout rather than on a partial, it was live on the favorable move.
            more = pnl(up)
            if x.end == stamp and not c.part:
                more = x.cash + x.units * (d - c.fee) * (up - x.exit)
            self.peak = max(self.peak, top + more)
        if c.tag:
            require(x.end)
            self.shadow = max(self.shadow, c.cash)
            self.peak = max(self.peak, self.cash)
            close(self.cash, self.mark)
        close(self.shadow, c.peak)

    def ledger(self):
        c, x = self.c, self.leg
        z = c.ledger()
        require(
            x.status != "request"
            and (not x.units or c.h.be <= x.signal < x.end <= (c.part or c.h.end))
        )
        z.update(
            core_net=z["net"],
            core_back=z["back"],
            core_peak=z["peak"],
            core_gross=z["gross"],
            core_fees=z["fees"],
            core_funding=z["funding"],
            tested=self.tested,
            blocked=self.blocked,
            pull=self.pull,
            **x.row(),
        )
        z.update(
            peak=self.peak,
            net=self.cash,
            back=self.peak - self.cash if self.peak > 0 else 0.0,
            gross=c.gross + x.gross,
            fees=c.cost + x.fees,
            funding=c.carry + x.carry,
            add_net=x.cash,
            gain=x.cash,
            change=(self.peak - self.cash if self.peak > 0 else 0.0) - z["core_back"],
        )
        return z
