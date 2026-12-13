"""Rolling 91-day cold starts, descriptive only. These windows overlap."""

import sys
from collections import defaultdict
from pathlib import Path

from compare import export
from trend70_data import RECENT, START, date, load
from wave71_book import run
from wave71_rank import DAY, screen
from wave71_run import stats
from wave71_trade import Rule


def main(folder, dest):
    data, specs, ranks = load(folder)
    candidates = defaultdict(list)
    for p in screen(data, specs, ranks):
        if p.kind == "B":
            candidates[p.drive].append(p)
    rates = {s: dict(f) for s, (_, f) in data.items()}
    rows = []
    for start in range(START, RECENT + 1, DAY):
        end = start + 91 * DAY
        ideas = [p for t in range(start, end, DAY) for p in candidates[t]]
        for label, rule in [
            ("base", Rule(timeout=DAY)),
            ("stress", Rule(fee=19, slip=5, timeout=DAY)),
        ]:
            b = run(ideas, data, specs, rates, rule, start, end)
            result = stats(b)[0]
            rows.append(
                dict(start=date(start), last=date(end - 1), mode=label, **result)
            )
        if len(rows) % 200 == 0:
            print(len(rows), flush=True)
    dest.mkdir()
    export(dest / "rolling.csv", rows)
    print("runs", len(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
