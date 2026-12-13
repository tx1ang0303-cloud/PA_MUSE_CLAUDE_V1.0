"""Complementary replay with a smaller add protected by the reference stop."""

import hashlib
import sys
from pathlib import Path

from scale81_size import propose
from scale81_trade import Position
from verify_minute import require


def check_addendum():
    p = Path(__file__).with_name("scale81_addendum.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest()
        == "25ec999b582819d999777cfec25d72d51fc480122b831efe40564f3faed51c06"
    )


class Shared(Position):
    def inspect(self, t, r, real):
        super().inspect(t, r, real)
        # Compute a new size BEFORE any submission. The actual live stop is unchanged.
        if self.ticket.signal:
            c = self.core
            self.ticket = propose(
                c, self.info, self.partial, self.ticket.signal, c.stop, self.carry
            )


if __name__ == "__main__":
    from scale81_run import main

    check_addendum()
    main(*map(Path, sys.argv[1:]), shared=True)
