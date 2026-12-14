"""Explicit same-pattern capacity with ordinary five-slot, pending-only replacement."""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path

from climax98_signal import check as previous
from edge93_signal import Account
from trend70_account import size
from verify_minute import require

ARMS = ("base", "yield", "mixed", "priority", "quota", "both")


def check():
    previous()
    t = Path(__file__).with_name("slots99_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(t.encode()).hexdigest()
        == "68fb1be594ddfb9e27ccbfc01a82d4bccf9d85818c796bc79906a4bb4b27aed9"
    )


def prices(p):
    d = p.side
    e = p.entry * (1 + d * 0.0005)
    s = (p.stop - d * 0.02 * p.entry) * (1 - d * 0.0005)
    return e, d * (e - s) + 0.0019 * (e + s)


def rank(p, arm):
    require(arm in ARMS)
    if arm == "yield":
        e, loss = prices(p)
        target = p.entry + 2 * p.side * p.R
        score = (p.side * (target - e) - 0.0019 * (target + e)) / loss
        return replace(p, score=round(score, 10))
    if arm in ("priority", "both") and p.source == "double":
        require(0 <= p.score < 5)
        return replace(p, score=round(p.score - 10, 10))
    return p


def propose(live, p, quota):
    # One release must resolve every constraint. A second cancellation is never allowed.
    old = live.get(p.s)
    if old and old.start:
        return None, "held"
    if quota and p.source == "double":
        group = [h for h in live.values() if h.p.source == "double"]
        require(len(group) <= 1)
        if group:
            if group[0].start or (old and old is not group[0]):
                return None, "cap"
            old = group[0]
    if old is None and len(live) == 5:
        options = [h for h in live.values() if not h.start]
        if not options:
            return None, "full"
        old = min(options, key=lambda h: (h.p.score, h.p.s))
    return old, ("priority" if old and old.p.score >= p.score else "")


class Slots(Account):
    def __init__(self, *args, quota, **kwargs):
        super().__init__(*args, **kwargs)
        self.quota = quota

    def admit(self, p):
        require(
            not self.rule.delay
            and self.rule.replace
            and (p.s, p.t) not in self.decisions
        )
        old, reason = propose(self.live, p, self.quota)
        if self.frozen:
            reason = "paused"
        kept = [h for h in self.live.values() if h is not old]
        reserved = sum(h.risk for h in kept)
        nominal = sum(h.nominal for h in kept)
        base = min(self.equity, self.settled, 500.0)
        spec = self.specs[p.s]
        sizing = size(p, spec, base, nominal, reserved)
        if not reason and sizing is None:
            reason = "budget"
        opened = " ".join(sorted(s for s, h in self.live.items() if h.start))
        pending = " ".join(sorted(s for s, h in self.live.items() if not h.start))
        self.decisions[(p.s, p.t)] = {
            "s": p.s,
            "t": p.t,
            "source": p.source,
            "score": p.score,
            "slots_before": len(self.live),
            "opened": opened,
            "pending": pending,
            "target": old.p.s if old else "",
            "target_score": old.p.score if old else "",
            "base": base,
            "reserve_before": reserved,
            "nominal_before": nominal,
            "verdict": reason or "pending",
        }
        if reason:
            self.reasons[reason] += 1
            return
        if old:
            self.cancel(old.p.s, p.t, "replace")
        h = self.trade_type(p, self.rule, float(spec["tickSz"]), sizing)
        self.live[p.s] = h
        require(
            len(self.live) <= 5
            and h.risk <= 0.0025 * base + 1e-8
            and reserved + h.risk <= 0.0125 * base + 1e-8
            and nominal + h.nominal <= 0.90 * base + 1e-8
        )
        if self.quota:
            require(sum(g.p.source == "double" for g in self.live.values()) <= 1)
        self.maxslots = max(self.maxslots, len(self.live))
        self.log.append(
            {
                "t": p.t,
                "s": p.s,
                "decision": p.t,
                "action": "pending",
                "score": p.score,
                "base": base,
                "reserve": reserved + h.risk,
                "nominal": nominal + h.nominal,
                "risk": h.risk,
                "slots": len(self.live),
            }
        )
