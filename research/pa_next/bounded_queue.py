"""Paper queue that preserves the incumbent's two budgets across cancellation."""

from allocation import PaperQueue, Request, money, propose, split_rooms
from edge_budget import swap_limit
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
    def __init__(
        self,
        snapshot,
        *,
        edges=None,
        dual=False,
        shock=False,
        upgrade=None,
        forecasts=None,
        projected_cap=False,
    ):
        super().__init__(snapshot)
        if type(dual) is not bool or dual and edges is not None:
            raise ValueError("choose a single comparison rule")
        self.dual = dual
        if type(shock) is not bool or (shock and not dual):
            raise ValueError("shock requires dual confirmation")
        self.shock = shock
        if forecasts is not None and (not shock or not isinstance(forecasts, dict)):
            raise ValueError("historical comparison requires strict replacement checks")
        self.forecasts = dict(forecasts) if forecasts is not None else None
        if type(projected_cap) is not bool or (projected_cap and forecasts is None):
            raise ValueError("missing projected cost estimates")
        self.projected_cap = projected_cap
        if upgrade is not None and (not shock or not isinstance(upgrade, dict)):
            raise ValueError("structural upgrade requires all dual stress checks")
        self.upgrade = dict(upgrade) if upgrade is not None else None
        self.edges = None if edges is None else dict(edges)

    @property
    def recheck(self):
        return self.dual or self.edges is not None

    def better(self, x, old):
        if not within(x, old):
            return False
        if self.dual:
            if not isinstance(old.request, Request):
                return False
            if self.forecasts is not None:
                from analog import upgrade

                if not upgrade(self.forecasts, x, old):
                    return False
            if self.upgrade is not None and (
                self.upgrade.get(old.request.plan) is not False
                or self.upgrade.get(x.plan) is not True
            ):
                return False
            if self.shock and x.margin > swap_limit(x.plan, old):
                return False
            # Compare both halves before cancellation and after the final resize.
            # Projected cash at target includes the collar; it is not a fill forecast.
            for bp in (14, 7, 19) if self.shock else (14,):
                before = split_rooms(old.request.plan, fee_bps=bp)
                after = split_rooms(x.plan, fee_bps=bp)
                if not before or not after or min(*before, *after) <= 0:
                    return False
                if any(
                    b * money(x.risk) - a * money(old.risk) <= money("0.00000002")
                    for a, b in zip(before, after, strict=True)
                ):
                    return False
            return True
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
                    self.recheck
                    and (
                        fresh.plan != self.waiting[1].plan
                        or not self.better(fresh, self.waiting[0])
                    )
                )
            ):
                # Still validate the receipt. Abandon a larger order even if funds freed.
                fresh = None
            return super().confirm(c, new, fresh)
