"""Historical only. Decisions at a completed close affect subsequent bars."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from lock94_trade import Lock
from pause95_signal import check as previous
from trend70_signals import snap
from verify_minute import require

ARMS = ("base", "late", "guard", "wave", "far", "high")
HOUR = 3600
DAY = 24 * HOUR


def check():
    previous()
    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("ride96_protocol.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "4eff22bfb779c82d40afd209830465f00d99c698784661de174372b6c5d3f2c4"
    )


def follows(a, end, d):
    end = end // 900 * 900
    i, j = a[:, 0].searchsorted([end - 4 * HOUR, end])
    x = a[i:j]
    if (
        len(x) != 16
        or not np.all(x[:, 0] == np.arange(end - 4 * HOUR, end, 900))
        or not np.all(x[:, 5] > 0)
    ):
        return False
    hi = d * x[:, 2 if d > 0 else 3]
    lo = d * x[:, 3 if d > 0 else 2]
    return bool(
        min(lo[8:]) > min(lo[:8]) and d * x[-1, 4] > max(d * x[8, 1], max(hi[:8]))
    )


class Ride(Lock):
    def __init__(self, *args, variant, feed, **kw):
        super().__init__(*args, **kw)
        require(variant in ARMS)
        self.variant = variant
        self.feed = feed
        self.trigger = 0
        self.moves = []

    def guard(self, end):
        d, h = self.d, self.h
        q = self.u * self.fraction
        require(q > 0 and self.peak > 0)
        goal = (0.75 if self.variant == "high" else 0.5) * self.peak + 0.0001 * h.e * q
        x = snap(
            (d * h.e + (goal - self.cash) / q) / (d - self.fee) / self.slip,
            self.tick,
            d,
        )
        old = h.stop
        now = d * max(d * old, d * x)
        if now <= 0 or not h.room(now):
            return False
        if not self.trigger or now != old:
            require(self.net(now * self.slip) >= goal - 1e-8)
            self.moves.append(
                [
                    int(end),
                    float(old),
                    float(now),
                    float(goal),
                    float(self.peak),
                    float(self.mark),
                    float(self.cash),
                    float(q),
                ]
            )
            if now != old:
                h.stop = now
                h.trail += 1
        return True

    def step(self, t, r, rate, last=False):
        h = self.h
        prior = h.stop
        super().step(t, r, rate, last)
        require(self.d * (h.stop - prior) >= -1e-10)
        v = self.variant
        if (
            v == "base"
            or not self.start
            or self.tag
            or h.cut
            or h.due
            or r is None
            or r[5] <= 0
        ):
            return
        end = t + h.rule.bar
        if self.trigger:
            if v != "far" and end % 900 == 0:
                self.guard(end)
            return
        if v in ("far", "high"):
            if not h.tp or not self.part or self.reason != "take":
                return
            x = snap(h.e + self.d * 6 * h.R, self.tick, self.d)
            if x <= 0 or self.d * (x - h.final) <= 0:
                return
            if v == "high" and (
                self.d * (h.last - h.e) < 3 * h.R or not self.guard(end)
            ):
                return
            h.final = x
        else:
            if (
                h.rule.timeout != DAY
                or end != (h.touch or self.start) + 23 * HOUR
                or self.mark < 0.5 * h.R * self.u
            ):
                return
            if v == "wave" and not follows(self.feed, end, self.d):
                return
            if not self.guard(end):
                return
            if v != "guard":
                h.rule = replace(h.rule, timeout=3 * DAY)
        self.trigger = end

    def ledger(self):
        return dict(
            **super().ledger(),
            anchor=int(self.h.touch or self.start),
            trigger=int(self.trigger),
            final_target=self.h.final,
            moves=json.dumps(self.moves, separators=(",", ":")),
        )
