"""Post-hoc confirmation: prevent a fresh order in an exited contract for the old horizon."""

from hashlib import sha256
from pathlib import Path

from recover100_trade import ARMS, Rebound
from recover100_trade import check as prior
from slots99_book import Slots
from verify_minute import require

EXTRA = {"wait": "whole", "wait_half": "half", "wait_any": "whole", "unwind": "defense"}
ALL = (*ARMS, *EXTRA)


def check():
    prior()
    require(
        sha256(
            Path(__file__)
            .with_name("recover100_followup.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "9c4276856162c43ea58615ee4201e1f7217df0b3316740defc7549f77b9fe169"
    )


class Extension(Rebound):
    def __init__(self, *args, variant, **kw):
        super().__init__(*args, style=EXTRA.get(variant, variant), **kw)
        self.variant = variant

    def post(self, at):
        # Only this decision gets a waiver of the previous green-close requirement.
        old = self.seen
        if self.variant in ("wait_any", "unwind"):
            self.seen = at
        super().post(at)
        self.seen = old


class Cooldown(Slots):
    def __init__(self, *args, variant, **kw):
        super().__init__(*args, quota=False, **kw)
        self.prevent = variant in EXTRA
        self.until = {}

    def step(self, t, data, indices, rates, last):
        n = len(self.trades)
        super().step(t, data, indices, rates, last)
        if self.prevent:
            for z in self.trades[n:]:
                if z["action"]:
                    self.until[z["s"]] = z["start"] + 86400

    def admit(self, p):
        if self.frozen or self.until.get(p.s, 0) <= p.t:
            return super().admit(p)
        require(p.s not in self.live)
        # Log the same snapshot as for other blocked orders without mutating any holding.
        self.frozen = True
        try:
            super().admit(p)
        finally:
            self.frozen = False
        row = self.decisions[p.s, p.t]
        require(row["verdict"] == "paused")
        row["verdict"] = "cooldown"
        self.reasons["paused"] -= 1
        self.reasons["cooldown"] += 1
