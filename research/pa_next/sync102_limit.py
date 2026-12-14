"""Exploratory limits from same-time reference quotes. Never inspect fills to size."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from slots99_book import propose
from sync102_signal import SyncBook
from trend70_account import size
from verify_minute import require

EXTRA = ("limited", "mature", "gentle", "stage")


def confirm():
    text = Path(__file__).with_name("sync102_followup.txt").read_text(encoding="utf8")
    require(
        sha256(text.encode()).hexdigest()
        == "5ef5a377546b73eed68c7f2ce93ee593c5cd6b1910777535db1ddcec69cd6a1c"
    )


@dataclass(frozen=True)
class Quote:
    base: float
    used: float
    risk: float


def authorize(ds):
    # Irrevocable decision-time fields. No trade outcome or future order state is passed on.
    return {
        (z["s"], z["t"]): Quote(z["base"], z["nominal_before"], z["reserve_before"])
        for z in ds
        if z["verdict"] == "pending"
    }


def capped(p, info, q, base, used, risk):
    ceiling = size(p, info, q.base, q.used, q.risk)
    require(ceiling is not None)
    cap = min(base, q.base)
    trial = size(p, info, cap, used, risk)
    if trial and trial[0] > ceiling[0] + 1e-10:
        # Cut only the order's budget. Leave a small fraction of one lot-pair for roundoff.
        unit = ceiling[2] / ceiling[0]
        cap = min(cap, (ceiling[0] + 0.1 * float(info["lotSz"])) * unit / 0.0025)
        test = size(p, info, cap, used, risk)
        require(test is None or test[0] <= ceiling[0] + 1e-10)
    return cap


class Limited(SyncBook):
    def __init__(self, *args, experiment, quotes, **kwargs):
        super().__init__(*args, study="together", **kwargs)
        require(experiment in EXTRA)
        self.extra = experiment
        self.quotes = quotes

    def admit(self, p):
        q = self.quotes[p.s, p.t]
        old, _ = propose(self.live, p, False)
        kept = [r for r in self.live.values() if r is not old]
        cap = capped(
            p,
            self.specs[p.s],
            q,
            min(500.0, self.equity, self.settled),
            sum(z.nominal for z in kept),
            sum(z.risk for z in kept),
        )
        # Slots uses the minimum budget during admission only. Do not book a cash change.
        prior = self.equity
        try:
            self.equity = cap
            super().admit(p)
        finally:
            self.equity = prior
        if self.decisions[p.s, p.t]["verdict"] == "pending":
            ceiling = size(p, self.specs[p.s], q.base, q.used, q.risk)
            require(self.live[p.s].lots <= ceiling[0] + 1e-10)

    def allow(self, tr, at):
        return self.extra not in ("mature", "stage") or at >= tr.start + 14400

    def target(self, tr):
        if self.extra in ("gentle", "stage") and not tr.h.be:
            return 0.0001 * tr.u * tr.h.e
        return super().target(tr)
