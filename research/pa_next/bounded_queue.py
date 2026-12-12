"""Paper queue that preserves the incumbent's two budgets across cancellation."""

from allocation import PaperQueue, Request, money, propose
from safety import positive


def within(new, old):
    return (
        isinstance(new, Request)
        and positive(new.risk)
        and positive(new.margin)
        and new.risk <= old.risk
        and new.margin <= old.margin
    )


class BoundedQueue(PaperQueue):
    def __init__(self, snapshot, *, edges=None):
        super().__init__(snapshot)
        self.edges = None if edges is None else dict(edges)

    def better(self, x, old):
        if not within(x, old):
            return False
        if self.edges is None:
            return True
        if old.request is None:
            return False

        # Key by the full immutable plan, including both targets and expiry.
        def value(p):
            row = self.edges.get(p)
            if not isinstance(row, tuple) or len(row) != 2:
                return None
            w, g = row
            if (
                type(w) is not int
                or (w + 28800 + 3 * 86400) % 604800
                or not w <= p.end < w + 604800
            ):
                return None
            return g if type(g) is int and 0 <= g <= 200 else None

        l, h = value(old.request.plan), value(x.plan)
        return (
            l is not None and h is not None and money(x.risk) * h > money(old.risk) * l
        )

    def preview(self, x, *, swap=True):
        return propose(self.snapshot, x, swap=swap, budget=self.better)

    def confirm(self, c, new, fresh):
        with self._lock:
            if self.waiting is not None and (
                not within(fresh, self.waiting[1])
                or (
                    self.edges is not None
                    and (
                        fresh.plan != self.waiting[1].plan
                        or not self.better(fresh, self.waiting[0])
                    )
                )
            ):
                # Still validate the receipt. Abandon a larger order even if funds freed.
                fresh = None
            return super().confirm(c, new, fresh)
