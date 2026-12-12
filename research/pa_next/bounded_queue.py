"""Paper queue that preserves the incumbent's two budgets across cancellation."""

from allocation import PaperQueue, Request, propose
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
    def preview(self, x, *, swap=True):
        return propose(self.snapshot, x, swap=swap, budget=within)

    def confirm(self, c, new, fresh):
        with self._lock:
            if self.waiting is not None and not within(fresh, self.waiting[1]):
                # Still validate the receipt. Abandon a larger order even if funds freed.
                fresh = None
            return super().confirm(c, new, fresh)
