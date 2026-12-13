"""Public data supplement for new PA44 direct signals. Offline verification uses the frozen arrays only."""

import sys
from pathlib import Path

from balance_study import StudyTape
from payoff_study import ranking
from recent_inputs import END, date, fetch, jobs
from signal_shape import deadline, screen
from verify_minute import require


def add(path, dest):
    dest.mkdir(exist_ok=True)
    with StudyTape(path) as tape:
        records = screen(tape, path, True)[1]
        missing = []
        for r in records:
            p = ranking(r, "floor")
            a, _ = tape.prices("late", p.symbol)
            lo, hi = a[:, 0].searchsorted([p.end, deadline(p)])
            if (hi - lo) * 60 != deadline(p) - p.end:
                missing.append(p)

        def recover(p):
            s = p.symbol
            spec = tape.meta[s]
            fetch(s, 0, date("11-26"), END, spec, dest)
            end = deadline(p)
            for t in range(p.end + 7140, end, 18000):
                fetch(s, 60, t, min(t + 18000, end), spec, dest)
            return s

        require(len(missing) == 2)
        print(jobs(missing, dest, recover))


if __name__ == "__main__":
    add(*map(Path, sys.argv[1:]))
