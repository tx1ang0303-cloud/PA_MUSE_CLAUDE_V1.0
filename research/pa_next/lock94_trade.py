"""Account-level early protection before the ordinary 1R/partial machinery."""

import json
from hashlib import sha256
from pathlib import Path

from edge93_signal import Trade
from edge93_signal import check as earlier
from trend70_signals import snap
from verify_minute import require

ARMS = (
    "bank",
    "first",
    "half",
    "swing",
    "weak",
    "leave",
    "mix",
    "renew",
    "mid",
    "late",
)


def check():
    earlier()
    extra = Path(__file__).with_name("lock94_extra.txt").read_text(encoding="utf8")
    require(
        sha256(extra.encode()).hexdigest()
        == "c70e29c88e878bdd272f14bd0a203e3f9acc2fadb9a1f863b4689e5b17074e53"
    )
    spec = Path(__file__).with_name("lock94_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(spec.encode()).hexdigest()
        == "8cce0bb1400ad6e6ec65f027045bd893a0a4dbaf54de497f04b38c3585fed183"
    )


def pattern(bars):
    if len(bars) < 3:
        return None, False
    a, b, c = bars
    pivot = b[2] if b[2] < min(a[2], c[2]) and c[3] > max(a[1], b[1]) else None
    fading = a[3] > b[3] > c[3] and c[3] < min(c[0], b[2]) and 2 * c[3] <= c[1] + c[2]
    return pivot, fading


def action(style, bars, unit_r):
    pivot, weak = pattern(bars)
    if style in ("mix", "leave") and weak and max(bars[-2][4], bars[-3][4]) > 0:
        return "open", None
    if style in ("mix", "swing") and pivot is not None:
        return "pivot", pivot
    if (
        style == "first"
        or (style == "half" and bars[-1][4] >= unit_r * 0.5)
        or (style == "weak" and weak)
    ):
        return "base", None
    return "", None


class Lock(Trade):
    def __init__(self, *args, style, **kw):
        require(style in ARMS)
        super().__init__(*args, **kw)
        self.style = style
        self.events = []
        self.bars = []
        self.partial_bar = None

    def append(self, t, r):
        step = self.h.rule.bar
        if t % 900 == 0:
            self.partial_bar = None
        if t - t % 900 <= self.start or r is None or r[5] <= 0:
            self.partial_bar = None
            self.bars.clear()
            return False
        d = self.d
        op, hi, lo, c = (
            d * r[1],
            d * r[2 if d == 1 else 3],
            d * r[3 if d == 1 else 2],
            d * r[4],
        )
        if not t % 900:
            self.partial_bar = (op, hi, lo)
        if self.partial_bar is None:
            return False
        a, h, l = self.partial_bar
        self.partial_bar = (a, max(h, hi), min(l, lo))
        if (t + step) % 900:
            return False
        self.bars = (self.bars + [(*self.partial_bar, c, self.mark)])[-3:]
        return True

    def step(self, t, r, rate, last=False):
        super().step(t, r, rate, last)
        h = self.h
        if (
            self.style == "bank"
            or not self.start
            or self.tag
            or self.part
            or h.be
            or h.cut
            or h.due
        ):
            return
        if not self.append(t, r):
            return
        require(self.fraction == 1 and h.R > 0)
        act, v = action(self.style, self.bars, h.R * self.u)
        at = t + h.rule.bar
        if self.style == "renew" and (self.mark >= 0.5 * h.R * self.u or self.events):
            act = "base"
        if (
            self.style in ("mid", "late")
            and at - self.start >= {"mid": 12, "late": 20}[self.style] * 3600
        ):
            act = "base"
        if not act:
            return
        if act == "open":
            h.due = at
            self.events.append([int(at), act, float(h.stop), 0.0])
            return
        floor = (
            h.e
            * self.u
            * (0.0005 if self.style in ("renew", "mid", "late") else 0.0001)
        )
        if act == "pivot":
            x = snap(self.d * (v - self.tick), self.tick, -self.d)
        else:
            x = snap(
                (self.d * h.e + (floor - self.cash) / self.u)
                / (self.d - self.fee)
                / self.slip,
                self.tick,
                self.d,
            )
        if x <= 0 or self.d * (x - h.stop) < self.tick * 0.99999 or not h.room(x):
            return
        if self.net(x * self.slip) < floor - 1e-10:
            return
        self.events.append([int(at), act, float(h.stop), float(x)])
        h.stop = x
        h.trail += 1

    def ledger(self):
        return dict(
            **super().ledger(), locks=json.dumps(self.events, separators=(",", ":"))
        )
