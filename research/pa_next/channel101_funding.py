"""Offline paid-half protection experiment. Never read a forward rate or schedule."""

import json
from hashlib import sha256
from pathlib import Path

from channel101_signal import check as prior
from edge93_signal import Trade
from trend70_signals import snap
from verify_minute import require
from wave71_audit import close

CLOCKS = ("hour", "eight", "small")


def check():
    prior()
    require(
        sha256(
            Path(__file__)
            .with_name("channel101_funding.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "7a3efe619144a13352004e06d01444046ca797a283d533db3a3eacb5f0fe3b5a"
    )


class Cushion(Trade):
    def __init__(self, *args, clock, **kwargs):
        require(clock in CLOCKS)
        super().__init__(*args, **kwargs)
        self.clock = clock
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
        if (at + 900) % (28800 if self.clock == "eight" else 3600):
            return
        require(self.fraction == 0.5 and self.u > 0 and self.part <= at)
        q = self.u / 2
        goal = self.half_net + q * (
            h.e * 0.0001 + h.last * (0.001 if self.clock == "small" else 0.0025)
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
            and (at + 900) % 3600 == 0
        )
        if clock == "eight":
            require((at + 900) % 28800 == 0)
        if target:
            require(d * (old - target) >= -tick * 1e-7)
        i = int(a[:, 0].searchsorted(at)) - 1
        require(a[i, 0] == at - step and a[i, 5] > 0)
        close(last, float(a[i, 4]))
        close(
            goal,
            paid + units * (entry + last * (10 if clock == "small" else 25)) / 20000,
        )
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
