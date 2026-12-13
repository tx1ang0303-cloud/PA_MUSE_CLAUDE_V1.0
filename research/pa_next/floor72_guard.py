"""Additional scenario: retain existing protection and commit to exit at next print."""

import sys
from pathlib import Path

from floor72_safety import Feasible, main
from verify_minute import require


class NextPrint(Feasible):
    def __init__(self, *args):
        super().__init__(*args)
        self.due = self.trigger = 0

    def step(self, t, r, rate, last=False):
        require(not self.tag)
        if self.due and r is not None and r[5] > 0:
            # No double exit if that same print also crosses the old stop.
            require(t >= self.due and r[0] == t and self.start and self.q > 0)
            self.observe_open(t, r, rate)
            self.carry += self.d * rate * self.q * self.last
            fill = r[1] * (1 - self.d * self.rule.slip / 10000)
            self.close(t, fill, "exit_next")
            return
        previous = self.skipped
        super().step(t, r, rate, last)
        if self.skipped > previous:
            require(not self.due and not self.tag)
            self.due = t + self.rule.bar
            self.trigger = self.last

    def ledger(self):
        return {**super().ledger(), "due": self.due, "observed": self.trigger}


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), NextPrint)
