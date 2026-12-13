"""Post-run sensitivity. Discard infeasible tightenings; preserve last valid stop."""

import sys
from pathlib import Path

from compare import export
from floor72_run import metrics, universes
from floor72_trade import POLICIES, Protected, Protection
from verify_minute import require
from wave71_book import run


class Feasible(Protected):
    def __init__(self, *args):
        super().__init__(*args)
        self.skipped = 0
        self.accepted = self.stop
        self.accept_count = 0

    def raise_stop(self, protect):
        # PA71 may update first, after which PA72 proposes a tighter stop in
        # the same bar. Retain the best candidate with at least one tick of room.
        old = self.stop
        super().raise_stop(protect)
        if self.d * (self.stop - old) <= 0:
            return
        if self.d * (self.last - self.stop) >= self.tick * (1 - 1e-7):
            self.accepted = self.stop
            self.accept_count += 1
        else:
            self.skipped += 1

    def step(self, t, r, rate, last=False):
        old = self.stop
        super().step(t, r, rate, last)
        # No new trigger may execute before the next bar, so rejected proposals
        # are removed before any comparison with a subsequent opening price.
        self.stop = self.accepted
        self.trail = self.accept_count
        require(self.d * (self.stop - old) >= 0)
        if self.d * (self.stop - old) > 0:
            require(self.d * (self.last - self.stop) >= self.tick * (1 - 1e-7))

    def ledger(self):
        return {**super().ledger(), "skipped": self.skipped}


def main(root, dest, trade_type=Feasible):
    dest.mkdir()
    results = []
    logs = []
    for window, plans, data, specs, lo, hi, modes in universes(root):
        if window not in ("full", "recent", "common"):
            continue
        rates = {s: dict(f) for s, (_, f) in data.items()}
        for mode, kw in modes.items():
            if mode == "delay":
                continue
            for policy in POLICIES:
                key = {"window": window, "mode": mode, "policy": policy}
                b = run(
                    plans,
                    data,
                    specs,
                    rates,
                    Protection(**kw, policy=policy),
                    lo,
                    hi,
                    trade_type=trade_type,
                )
                info, _ = metrics(b)
                # "raised" in the research class counts proposals, not acknowledgements.
                info.pop("adjusted")
                results.append(
                    {
                        **key,
                        **info,
                        "affected": sum(x["skipped"] > 0 for x in b.trades),
                        "skipped": sum(x["skipped"] for x in b.trades),
                    }
                )
                logs.extend({**key, **x} for x in b.trades)
        print(window, ",".join(modes), flush=True)
    export(dest / "feasible.csv", results)
    export(dest / "trades.csv", logs)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
