"""Sensitivity of equity-swap execution to public snapshots. Signal clocks stay frozen."""

from datetime import datetime, timezone
from pathlib import Path

from archive import TZ
from balance_study import StudyTape
from chain_check import verify_positions
from compare import export
from depth_extract import DELAYS
from entry_study import FIELDS
from lock_audit import verify_book
from lock_depth import Execution, quotes
from lock_sample import legs
from retest_queue import prepare
from retest_source import DATES
from retest_study import ARMS, FEES, book, policy
from verify_minute import require
from window_costs import concentration


def sample(src, folder, dest):
    dest.mkdir()
    rows, _, _, _, events, _ = prepare(folder)
    observations = []
    with StudyTape(src) as tape:
        for mode, entries in events.items():
            for k, e in entries.items():
                if e["market"] != "stock":
                    continue
                s = e["symbol"]
                a, _ = tape.prices("late", s)
                for leg, t, px, kind in legs(e):
                    b = a[a[:, 0].searchsorted(t)]
                    require(b[0] == t and b[5] > 0)
                    observations.append(
                        dict(
                            key=k,
                            rule=mode,
                            leg=leg,
                            symbol=s,
                            time=t,
                            kind=kind,
                            px=px,
                            op=b[1],
                            high=b[2],
                            low=b[3],
                            close=b[4],
                            turnover=b[5],
                            trades_day=datetime.fromtimestamp(t, TZ).date().isoformat(),
                            book_day=datetime.fromtimestamp(t, timezone.utc)
                            .date()
                            .isoformat(),
                        )
                    )
    export(dest / "sample.csv", observations)
    export(dest / "plans.csv", list(rows.values()))
    (dest / "specs.json").write_bytes((src / "specs.json").read_bytes())


def stress(src, dest):
    n = "late"
    out = dest / "stock"
    out.mkdir()
    data = prepare(dest / n)
    rows, plans, _, _, events, _ = data
    rules = tuple(events)
    periods = dict.fromkeys(plans, n)
    result = []
    with StudyTape(src) as tape:
        shots = quotes(
            src / "depth.json",
            list(plans.values()),
            rows,
            tape.meta,
            events,
            rules=rules,
        )
        lookup = {
            (k, m, l, t): z
            for (k, m, l), runs in shots.items()
            for t, z in runs.items()
        }
        for label, (family, c, g) in ARMS.items():
            seq, entries, pending = policy(label, data)
            modes = {
                k: next(m for m in rules if events[m].get(k) is e)
                for k, e in entries.items()
            }
            for bp in FEES:
                for lag in DELAYS:
                    pricing = {
                        m: Execution(shots, m, bp, lag, rules=rules) for m in rules
                    }

                    def fill(p, e, q):
                        return pricing[modes[p.key]](p, e, q)

                    t, d, h, counts, cash, journal = book(
                        n, tape, data, seq, entries, pending, bp, execution=fill
                    )
                    _, _, _, risk = verify_positions(
                        t, entries, tape, periods, bp, journal, bounds=DATES[n]
                    )
                    log = []
                    for m, engine in pricing.items():
                        subset = [r for r in t if modes[r["key"]] == m]
                        verify_book(d, subset, engine.log, lookup, m, lag)
                        log.extend(dict(rule=label, path=m, **r) for r in engine.log)
                    key = f"{label}_{bp}_{lag}"
                    export(out / (key + "_quotes.csv"), log)
                    export(
                        out / (key + "_trades.csv"),
                        [{k: r[k] for k in FIELDS} for r in t],
                    )
                    result.append(
                        dict(
                            label=label,
                            fee=bp,
                            lag=lag,
                            **concentration(t),
                            **risk,
                            **cash,
                            equity=sum(r["market"] == "stock" for r in t),
                            rejected=counts.get("book_reject", 0),
                        )
                    )
    export(out / "sensitivity.csv", result)
    print("book", len(result))


if __name__ == "__main__":
    import sys

    mode, *args = sys.argv[1:]
    {"sample": sample, "stress": stress}[mode](*map(Path, args))
