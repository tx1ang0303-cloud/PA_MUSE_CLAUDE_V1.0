"""Paper queue that preserves the incumbent's two budgets across cancellation."""

from allocation import Decision, PaperQueue, Request, propose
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
    def submit(self, x, *, swap=True):
        with self._lock:
            if self.frozen or self.waiting is not None:
                return Decision("blocked")
            d = propose(self.snapshot, x, swap=swap)
            if d.action == "await_cancel":
                old = next(r for r in self.snapshot.slots if r.key == d.victim)
                if not within(x, old):
                    return Decision("hold", x.plan.key)
            return super().submit(x, swap=swap)

    def confirm(self, c, new, fresh):
        with self._lock:
            if self.waiting is not None and not within(fresh, self.waiting[1]):
                # Still validate the receipt. Abandon a larger order even if funds freed.
                fresh = None
            return super().confirm(c, new, fresh)
