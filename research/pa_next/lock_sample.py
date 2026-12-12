"""Every entry-eligible equity path, including reduced losers. No realized P&L selection."""

from datetime import datetime, timezone
from pathlib import Path

from archive import TZ
from balance_study import StudyTape
from chain_study import load
from compare import export, loadcsv
from legs_inputs import rates
from lock_guard import RULES
from regime_study import replay
from verify_minute import require


def legs(e):
    yield "entry", e["entry_time"], e["entry"], "entry"
    if e["trim"]:
        yield "trim", e["trim"], e["trim_px"], "trim"
    if e["first"]:
        yield "first", e["first"], e["half"], "first"
    yield "exit", e["exit_end"] - 60, e["final_px"], e["reason"]


def make(src, bank, path):
    periods, _, events, pools = load(src, bank)
    table = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    samples = []
    with StudyTape(src) as tape:
        for p in pools["focus"][0]:
            if p.market != "stock" or p.key not in events["staged"]:
                continue
            s = p.symbol
            a, f = tape.prices(periods[p.key], s)
            for rule in ("staged", *RULES):
                e = replay(
                    p,
                    table[p.key],
                    tape.meta,
                    set(),
                    a,
                    rates(f, p.end),
                    rule="reserve",
                    overlay=rule,
                )
                require(e is not None)
                for leg, t, px, kind in legs(e):
                    bar = a[a[:, 0].searchsorted(t)]
                    require(bar[0] == t and bar[5] > 0)
                    samples.append(
                        dict(
                            key=p.key,
                            rule=rule,
                            leg=leg,
                            symbol=s,
                            time=t,
                            kind=kind,
                            px=px,
                            op=bar[1],
                            high=bar[2],
                            low=bar[3],
                            close=bar[4],
                            turnover=bar[5],
                            trades_day=datetime.fromtimestamp(t, TZ).date().isoformat(),
                            book_day=datetime.fromtimestamp(t, timezone.utc)
                            .date()
                            .isoformat(),
                        )
                    )
    export(path, samples)
    print(len(samples), len(set(x["key"] for x in samples)))


if __name__ == "__main__":
    import sys

    make(*map(Path, sys.argv[1:]))
