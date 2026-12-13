"""Exploratory holding deadline anchored to observed first trigger."""

import hashlib
from pathlib import Path

from channel82_wait import Position, confirm
from verify_minute import require


def check_expiry():
    confirm()
    t = Path(__file__).with_name("channel82_expiry.txt").read_text(encoding="utf8")
    require(
        hashlib.sha256(t.encode()).hexdigest()
        == "26c7b61a2465fab90c2010de3278e89ffb24f6721254896a6ce6831a0749562a"
    )


class Anchored(Position):
    def step(self, t, r, rate, last=False):
        cap = bool(
            self.start
            and self.touch
            and r is not None
            and r[5] > 0
            and t + self.rule.bar >= self.touch + self.rule.timeout
        )
        super().step(t, r, rate, last or cap)
        if cap and not last and self.tag == "horizon":
            self.tag = "time"
        if cap:
            require(bool(self.tag))
