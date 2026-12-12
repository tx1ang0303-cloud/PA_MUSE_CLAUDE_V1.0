"""Minute acknowledgement stress. Only expose bars closed strictly before the queried clock."""

from dataclasses import replace

import numpy as np

from swing_study import cash_cap


class PaperDelay:
    def __init__(self, seq, price):
        self.log = []
        self.windows = {}
        for p in seq:
            a = price(p.symbol)
            i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
            # The source may stop at exit. Only require continuity up to each actual query.
            self.windows[p.key] = np.array(a[i:j], copy=True)
        self.readings = {}

    def read(self, p, at):
        if type(at) is not int or at % 60 or not p.end <= at < p.expiry:
            raise ValueError("outside request window")
        k = p.key, at
        if k not in self.readings:
            a = self.windows[p.key]
            past = a[: a[:, 0].searchsorted(at)]
            if (
                not len(past)
                or past[0, 0] != p.end - 900
                or not (np.diff(past[:, 0]) == 60).all()
            ):
                raise ValueError("incomplete prior minutes")
            live = past[(past[:, 0] >= p.end) & (past[:, 5] > 0)]
            touched = bool(
                np.any(p.side * (live[:, 2 if p.side == 1 else 3] - p.entry) >= 0)
            )
            if not touched and past[-1, 0] != at - 60:
                raise ValueError("incomplete observation")
            self.readings[k] = touched, 0.0 if touched else float(cash_cap(past, at))
        return self.readings[k]

    def cap(self, p, at, ceiling):
        return min(ceiling, self.read(p, at)[1])

    def crossed(self, p, at):
        return self.read(p, at)[0]

    def advance(self, s, at):
        rows = []
        for slot in s.slots:
            if slot.state == "working" and self.crossed(slot.request.plan, at):
                # Retain the whole slot and settle it against the unmodified entry tape later.
                slot = replace(slot, version="touch-unresolved")
            rows.append(slot)
        return replace(s, now=at, slots=tuple(rows))
