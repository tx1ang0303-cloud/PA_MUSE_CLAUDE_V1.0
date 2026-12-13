"""Single-wallet replay spanning all instruments and overlapping samples, with no resets."""

import sys
from math import fsum
from pathlib import Path
from types import SimpleNamespace

from analog_queue import compare
from analog_study import account, depth_execution
from archive import utc
from attempt_study import MODES, QUEUE, RULES, prepare, select
from balance_study import StudyTape
from chain_check import resample, verify_positions
from compare import export
from entry_study import FIELDS, weekly
from lock_audit import verify_book
from lock_depth import quotes
from session_study import WINDOWS, build
from session_study import select as parent_view
from verify_minute import require, same
from window_costs import concentration

SPAN = (WINDOWS["new"][0], WINDOWS["late"][1])
FEES = (7, 14, 19)


class Union:
    def __init__(self, original, extra):
        require(not set(original.meta) & set(extra.meta))
        self.meta = original.meta | extra.meta
        self.original = original
        self.extra = extra

    def prices(self, n, s):
        return (self.original if s in self.original.meta else self.extra).prices(n, s)


def join(first, second):
    require(not set(first.plans) & set(second.plans))
    data = SimpleNamespace(
        bounds={"all": SPAN},
        events={m: first.events[m] | second.events[m] for m in first.events},
    )
    for k in ("plans", "pending", "caps", "table", "series", "guards", "windows"):
        setattr(data, k, getattr(first, k) | getattr(second, k))
    return data


def portfolio(db, n, rule):
    require(n == "all")
    views = [
        (parent_view if rule == "aligned" else select)(db, s, rule) for s in WINDOWS
    ]
    seq = sorted([p for v in views for p in v.seq], key=lambda p: (p.end, p.symbol))
    entries = {k: r for v in views for k, r in v.entries.items()}
    modes = {k: r for v in views for k, r in v.modes.items()}
    require(len(seq) == len(modes) == len({(p.end, p.symbol) for p in seq}))
    return SimpleNamespace(
        seq=seq, modes=modes, entries=entries, pending=db.pending, rank=None
    )


def analyze(out, tape, db, rule, shots, lookup, start, bp, lag):
    v = portfolio(db, "all", rule)
    prices = v.entries
    execute = None
    if lag:
        execute, engines, prices = depth_execution(
            tape, db, v, shots, bp, lag, MODES, SPAN, True
        )
    deals, orders, hist, c, money, cash = account(
        db, tape, v, bp, start, execution=execute
    )
    bounds = (start, SPAN[1])
    _stamps, _nav, peaks, risk = verify_positions(
        deals, prices, tape, db.series, bp, cash, bounds=bounds
    )
    if lag:
        for m, engine in engines.items():
            verify_book(
                orders,
                [t for t in deals if v.modes[t["key"]] == m],
                engine.log,
                lookup,
                m,
                lag,
            )
    stats = concentration(deals)
    weeks = weekly(cash, bounds)
    same(weeks.sum(), stats["net"])
    stocks = [d for d in deals if d["market"] == "stock"]
    captured = fsum(min(r["peak"], max(0, r["net"])) for r in peaks)
    peak = fsum(r["peak"] for r in peaks)
    z = dict(
        label=rule,
        bp=bp,
        lag=lag,
        start=start,
        orders=len(orders),
        slots=c["peak_slots"],
        **stats,
        **risk,
        **money,
        **resample(weeks),
        stock=len(stocks),
        stock_net=fsum(t["net"] for t in stocks),
        peaks=peak,
        captured=captured,
        returned=peak - captured,
        trim=sum(bool(t["trim"]) for t in deals),
        worst=min([0.0] + [d["net"] for d in deals]),
    )
    if start == SPAN[0] and bp == 14 and lag in (0, 250):
        key = rule + "_" + str(lag)
        export(out / (key + "_deals.csv"), [{f: r[f] for f in FIELDS} for r in deals])
        for name, values in [
            ("peaks", peaks),
            ("cash", cash),
            ("slots", hist),
            ("orders", orders),
        ]:
            export(out / (key + "_" + name + ".csv"), values)
    return z


def run(src, extra, main, ext, out):
    out.mkdir()
    with StudyTape(src) as a, StudyTape(extra) as b:
        tape = Union(a, b)
        old = join(build(a, src, modes=("plain",)), build(b, extra, modes=("plain",)))
        catalogs = [prepare(a, src), prepare(b, extra)]
        db = join(*catalogs)
        shots = {}
        for data, folder in zip(catalogs, [main, ext], strict=True):
            shots.update(
                quotes(
                    folder / "evidence/depth.json",
                    list(data.plans.values()),
                    data.table,
                    tape.meta,
                    data.events,
                    rules=MODES,
                    rollover=True,
                )
            )
        lookup = {
            (k, m, l, t): q
            for (k, m, l), runs in shots.items()
            for t, q in runs.items()
        }
        rows = []
        for name in ("aligned", *RULES):
            for start in (SPAN[0], WINDOWS["late"][0], utc("2026-06-01") // 1000):
                for bp in FEES:
                    for lag in (
                        (0,)
                        if name == "aligned" or start != SPAN[0]
                        else (0, 50, 250, 1000)
                    ):
                        z = analyze(
                            out,
                            tape,
                            old if name == "aligned" else db,
                            name,
                            shots,
                            lookup,
                            start,
                            bp,
                            lag,
                        )
                        rows.append(z)
                        if bp == 14 and not lag and start == SPAN[0]:
                            print(
                                name,
                                z["n"],
                                round(z["net"], 4),
                                round(z["excluding_best"], 4),
                                z["positive_to_loss"],
                                round(z["back"], 4),
                                flush=True,
                            )
        export(out / "summary.csv", rows)
        compare("all", tape, db, out / "queue", rules=QUEUE, selector=portfolio)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
