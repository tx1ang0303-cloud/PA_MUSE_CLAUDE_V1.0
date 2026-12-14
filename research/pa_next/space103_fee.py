"""Offline paid-half protection experiment. Never read a forward rate or schedule."""

import json
from hashlib import sha256
from pathlib import Path

from edge93_signal import Trade
from space103_signal import check as prior
from trend70_signals import snap
from verify_minute import require
from wave71_audit import close

CLOCKS = ("last", "week", "fixed")


def check():
    prior()
    require(
        sha256(
            Path(__file__)
            .with_name("space103_followup.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "438f6d0bfe9e7d6cd4e43af25c67ec1d466b8e43f503b5c46f4990f2b835cc2e"
    )


def reserve(rates, at, d, clock):
    require(clock in CLOCKS)
    if clock == "fixed":
        return 0.0025
    lo, hi = rates[:, 0].searchsorted([at - 7 * 86400, at])
    if lo == hi:
        return 0.0
    charged = d * rates[lo:hi, 1]
    return float(max(0.0, charged[-1] if clock == "last" else max(charged)))


class Cushion(Trade):
    def __init__(self, *args, clock, tape, **kwargs):
        require(clock in CLOCKS)
        super().__init__(*args, **kwargs)
        self.clock = clock
        self.fees_history = tape[self.p.s][1]
        self.guards = []

    def step(self, t, r, rate, last=False):
        super().step(t, r, rate, last)
        h = self.h
        at = t + h.rule.bar
        if (
            self.tag
            or not self.part
            or self.half_net <= 1e-8
            or h.due
            or r is None
            or r[5] <= 0
        ):
            return
        if at % 3600 not in (0, 2700):
            return
        require(self.fraction == 0.5 and self.u > 0 and self.part <= at)
        q = self.u / 2
        goal = self.half_net + q * (
            h.e * 0.0001 + h.last * reserve(self.fees_history, at, self.d, self.clock)
        )
        old = h.stop
        current = self.net(old * self.slip)
        if current >= goal - 1e-10:
            return
        wanted = snap(
            (self.d * h.e + (goal - self.cash) / q) / (self.d - self.fee) / self.slip,
            self.tick,
            self.d,
        )
        require(
            self.d * (wanted - old) > 0 and self.net(wanted * self.slip) >= goal - 1e-8
        )
        ok = wanted > 0 and h.room(wanted)
        self.guards.append(
            (int(at), float(old), float(wanted), goal, float(h.last), int(ok))
        )
        if ok:
            h.stop = wanted
            h.trail += 1

    def ledger(self):
        return super().ledger() | {
            "guards": json.dumps(self.guards, separators=(",", ":"))
        }


def verify(z, tape, tick, clock):
    # Independent reconstruction from opening fee, both half quantities and raw rates.
    a, f = tape
    start, part, end, d = map(int, (z["start"], z["part"], z["end"], z["side"]))
    step = 60 if "minute" in z["mode"] else 900
    fee, slip = (0.0019, 1 - d * 0.0005) if "stress" in z["mode"] else (0.0014, 1.0)
    entry, units, exit1, paid = map(
        float, (z["fill"], z["u"], z["partial"], z["half_net"])
    )
    prev = 0
    target = 0.0
    for at, old, new, goal, last, ok in json.loads(z["guards"]):
        require(
            0 < part <= at < end
            and paid > 1e-8
            and prev < at
            and at % 3600 in (0, 2700)
        )

        if target:
            require(d * (old - target) >= -tick * 1e-7)
        i = int(a[:, 0].searchsorted(at)) - 1
        require(a[i, 0] == at - step and a[i, 5] > 0)
        close(last, float(a[i, 4]))
        known = [d * b for _, b in f[(f[:, 0] < at) & (f[:, 0] >= at - 604800)]]
        pad = (
            0.0025
            if clock == "fixed"
            else max([0.0] + (known[-1:] if clock == "last" else known))
        )
        close(goal, paid + units * 0.5 * (entry * 0.0001 + last * pad))
        carry = 0.0
        for time, rate in f[f[:, 0].searchsorted(start + 1) : f[:, 0].searchsorted(at)]:
            j = int(a[:, 0].searchsorted(time)) - 1
            while j >= 0 and a[j, 5] <= 0:
                j -= 1
            require(j >= 0 and a[j, 0] >= start)
            carry += d * rate * units * a[j, 4] * (0.5 if time >= part else 1.0)

        def proceeds(x, carry=carry):
            avg = (exit1 + slip * x) / 2
            return units * (d * (avg - entry) - fee * (entry + avg)) - carry

        require(
            proceeds(old) < goal
            and proceeds(new) >= goal - 1e-8
            and proceeds(new - d * tick) < goal + 1e-8
        )
        require(d * (new - old) > 0 and abs(new / tick - round(new / tick)) < 1e-5)
        require(bool(ok) == bool(new > 0 and d * (last - new) >= tick * (1 - 1e-7)))
        if ok:
            target = new
        prev = at
    if target:
        require(d * (float(z["floor"]) - target) >= -tick * 1e-7)
    return int(bool(target))
