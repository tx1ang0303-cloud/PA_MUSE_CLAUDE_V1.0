"""Synchronized profit and adverse bar study. All changes take effect next bar."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from channel101_funding import check as parent_check
from slots99_book import Slots
from trend70_signals import snap
from verify_minute import require
from wave71_rank import FOUR

ARMS = ("base", "turn", "own", "drive", "runner", "together", "pairs", "blend")


def check():
    parent_check()
    src = Path(__file__).with_name("sync102_protocol.txt").read_text(encoding="utf8")
    require(
        sha256(src.encode()).hexdigest()
        == "0be417ff93ab76fffa46bc52bca45ab42520aca8158a50409e509a61ab2827fc"
    )


def partners(plans):
    # A batch can see simultaneous eligible signals, never subsequent fills.
    seen = defaultdict(dict)
    result = {}
    for p in plans:
        seen[p.m][p.s, p.t] = p.t
    for p in plans:
        result[p.s, p.t] = sorted(
            {s for (s, t) in seen[p.m] if s != p.s and p.t - FOUR <= t <= p.t}
        )
    return result


def quarter(a, at, start, step):
    if at - 900 <= start:
        return None
    j = int(a[:, 0].searchsorted(at))
    n = 900 // step
    if j < n or a[j - n, 0] != at - 900 or a[j - 1, 0] != at - step or a[j - 1, 5] <= 0:
        return None
    if n == 1:
        return a[j - 1, 2], a[j - 1, 3], a[j - 1, 4]
    b = a[j - n : j]
    if any(y - x != step for x, y in zip(b[:-1, 0], b[1:, 0])):
        return None
    live = b[b[:, 5] > 0]
    return max(live[:, 2]), min(live[:, 3]), live[-1, 4]


def protect(tr, target):
    h = tr.h
    old = h.stop
    if h.due or h.cut:
        return "due", old
    if tr.mark <= 1e-8:
        return "red", old
    if tr.net(old * tr.slip) >= target - 1e-10:
        return "ahead", old
    q = tr.u * tr.fraction
    require(q > 0 and not tr.tag)
    x = snap(
        (tr.d * h.e + (target - tr.cash) / q) / (tr.d - tr.fee) / tr.slip, tr.tick, tr.d
    )
    require(tr.d * (x - old) > 0 and tr.net(x * tr.slip) >= target - 1e-8)
    if x <= 0 or not h.room(x):
        return "room", x
    h.stop = x
    h.trail += 1
    return "raised", x


class SyncBook(Slots):
    def __init__(self, *args, study, **kwargs):
        super().__init__(*args, quota=False, **kwargs)
        require(study in ARMS)
        self.study = study
        self.events = []
        self.last_bar = {}
        self.push = {}

    def allow(self, tr, at):
        return True

    def target(self, tr):
        return tr.mark / 2

    def step(self, t, data, indices, rates, last):
        super().step(t, data, indices, rates, last)
        at = t + self.rule.bar
        if at % 900 or self.study in ("pairs", "base"):
            return
        snap_now = {}
        strong = defaultdict(list)
        for s, tr in sorted(self.live.items()):
            if not tr.start:
                continue
            current = quarter(data[s][0], at, tr.start, self.rule.bar)
            if current is None:
                continue
            key = s, tr.start
            previous = self.last_bar.get(key)
            self.last_bar[key] = (at, current)
            adverse = bool(
                previous
                and previous[0] == at - 900
                and (
                    current[2] < previous[1][1]
                    if tr.d > 0
                    else current[2] > previous[1][0]
                )
            )
            if tr.mark >= 0.5 * tr.h.R * tr.u:
                strong[tr.p.m].append(s)
            snap_now[s] = (key, tr, adverse)

        # Freeze all peer state before the first order decision for this timestamp.
        trouble = defaultdict(list)
        armed = []
        own = self.study == "own"
        for s, (key, tr, adverse) in snap_now.items():
            market = tr.p.m
            if s in strong[market] and (own or len(strong[market]) >= 2):
                self.push[key] = at
            stamp = self.push.get(key)
            if stamp is None or at - stamp > FOUR:
                continue
            if adverse:
                trouble[market].append(s)
            armed.append((s, tr, stamp, adverse))
        for s, tr, stamp, adverse in armed:
            if self.study == "drive":
                if at != stamp:
                    continue
            elif not adverse:
                continue
            if self.study == "runner" and not (tr.part and tr.half_net > 1e-8):
                continue
            if self.study == "together" and len(trouble[tr.p.m]) < 2:
                continue
            if not self.allow(tr, at):
                continue
            old = tr.h.stop
            kind, wanted = protect(tr, self.target(tr))
            self.events.append(
                dict(
                    s=s,
                    start=tr.start,
                    at=at,
                    push=stamp,
                    adverse=int(adverse),
                    together=" ".join(trouble[tr.p.m]),
                    mark=tr.mark,
                    paid=tr.half_net,
                    qty=tr.u * tr.fraction,
                    old=old,
                    wanted=wanted,
                    action=kind,
                )
            )
