"""PA37. Entry timing experiments on frozen PA36 signals. Offline books only."""

import json
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from analog import NAMES
from analog_queue import compare
from analog_study import collect, run_one, stock
from archive import TZ
from balance_study import StudyTape
from compare import export
from legs_inputs import rates
from lock_sample import legs
from regime_study import replay
from retest_study import reservation
from verify_minute import require
from window_order import Pending

MODES = ("plain", "zero", "confirm5", "confirm0", "return", "early")
POOLS = ("both", "trend", "retest")
RULES = {scope + "-" + m: (scope, m) for scope in POOLS for m in MODES}
QUEUE = ("both-plain", "both-zero", "both-confirm5", "both-return")


def baseline(label):
    return RULES[label][0] + "-plain"


def pulled(p, w, confirm, arm, tick):
    """Re-evaluate the entire post-confirmation interval, independent of a continuation hit."""
    require(arm > p.end and arm < p.expiry and tick > 0 and confirm.cap >= 90)
    d = p.side

    def finish(reason, t=0, breach=0):
        return Pending(
            reason, int(t) + 60 if t else p.expiry, confirm.cap, 0, int(t), int(breach)
        )

    for t, o, h, l, c, v in w[15:]:
        if t < arm or v <= 0:
            continue
        fav, adv = (h, l) if d == 1 else (l, h)
        if d * (o - p.partial) >= 0:
            return finish("spent")
        if d * (p.entry - adv) >= tick * (1 - 1e-8):
            return finish("trigger", t, t if d * (adv - p.stop) <= 0 else 0)
        if d * (fav - p.partial) >= 0:
            return finish("spent")
    return finish("expired")


def build(src, tape):
    db = collect(src, tape)
    db.original = db.events
    db.events = {"plain": db.original["plain"], **{m: {} for m in MODES[1:]}}
    db.states = {m: {} for m in MODES}
    db.arm = {}
    for k, p in db.plans.items():
        w = db.windows[k]
        r = db.table[k]
        s = p.symbol
        a, f = tape.prices(db.series[k], s)
        first = db.pending[k]
        confirm, arm = reservation(p, w, True)
        require(not arm or first.hit and arm == first.hit + 60)
        wait = (
            pulled(p, w, confirm, arm, float(tape.meta[s]["tickSz"]))
            if arm
            else confirm
        )
        for m in MODES:
            immediate = m in ("plain", "zero")
            item = first if immediate else wait if m in ("return", "early") else confirm
            active = p.end if immediate else arm
            db.arm[k, m] = active
            db.states[m][k] = item
            if m == "plain" or not item.hit:
                continue
            require(p.end <= active <= item.hit < p.expiry)
            kind = (
                "pullback"
                if m in ("return", "early")
                else "exact"
                if m in ("zero", "confirm0")
                else None
            )
            e = replay(
                p,
                r,
                tape.meta,
                {s} if int(r["hold"]) else set(),
                a,
                rates(f, p.end),
                rule="reserve",
                overlay="staged",
                not_before=active,
                net_guard="trail" if m == "early" else None,
                entry_test=kind,
            )
            if e:
                require(
                    e["entry_time"] == item.hit
                    and not e["missing"]
                    and p.side * (e["stop"] - p.stop) >= 0
                )
                if kind:
                    require(p.entry == e["entry"])
                db.events[m][k] = e
            else:
                require(kind != "pullback")
    require(db.events["early"].keys() == db.events["return"].keys())
    require(db.events["zero"].keys() <= db.events["plain"].keys())
    require(db.events["confirm0"].keys() <= db.events["confirm5"].keys())
    return db


def select(db, n, label):
    group, mode = RULES[label]
    seen = Counter(
        (p.end, p.symbol) for k, p in db.plans.items() if db.table[k]["sample"] == n
    )
    seq = [
        p
        for k, p in db.plans.items()
        if db.table[k]["sample"] == n
        and (
            seen[p.end, p.symbol] == 1
            if group == "both"
            else db.table[k]["source"] == group
        )
    ]
    return SimpleNamespace(
        seq=seq,
        entries={
            p.key: db.events[mode][p.key] for p in seq if p.key in db.events[mode]
        },
        modes={p.key: mode for p in seq},
        pending=db.states[mode],
        rank=None,
    )


def evidence(tape, db, dest, *, modes=MODES):
    dest.mkdir(parents=True)
    clocks = []
    sample = []
    for k, p in db.plans.items():
        for m in modes:
            e = db.events[m].get(k)
            clocks.append(
                dict(
                    key=k,
                    mode=m,
                    sample=db.table[k]["sample"],
                    source=db.table[k]["source"],
                    market=p.market,
                    arm=db.arm[k, m],
                    **asdict(db.states[m][k]),
                    fill=int(bool(e)),
                )
            )
            if not e or p.market != "stock":
                continue
            s = p.symbol
            prices, _ = tape.prices(db.series[k], s)
            for leg, t, px, kind in legs(e):
                b = prices[prices[:, 0].searchsorted(t)]
                require(b[0] == t and b[5] > 0)
                through = ""
                if leg == "entry" and "return" in modes and m in ("return", "early"):
                    from decimal import Decimal

                    through = str(
                        Decimal(str(p.entry)) - p.side * Decimal(tape.meta[s]["tickSz"])
                    )
                sample.append(
                    dict(
                        key=k,
                        rule=m,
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
                        through=through,
                    )
                )
    export(dest / "sample.csv", sample)
    export(dest / "clocks.csv", clocks)
    (dest / "events.json").write_text(json.dumps(db.events, allow_nan=False))
    print("paths", len(clocks), len(sample), {m: len(v) for m, v in db.events.items()})


if __name__ == "__main__":
    import sys

    source, destination, *actions = sys.argv[1:]
    src, dest = Path(source), Path(destination)
    with StudyTape(src) as tape:
        db = build(src, tape)
        for name in actions or (
            "evidence",
            *NAMES,
            *[x + "_queue" for x in NAMES],
            "stock",
        ):
            if name == "evidence":
                evidence(tape, db, dest / "evidence")
            elif name in NAMES:
                run_one(
                    name,
                    tape,
                    db,
                    dest,
                    rules=RULES,
                    selector=select,
                    reference=baseline,
                )
            elif name == "stock":
                stock(tape, db, src, dest, rules=RULES, selector=select, modes=MODES)
            elif name in (n + "_queue" for n in NAMES):
                compare(name[:-6], tape, db, dest / name, rules=QUEUE, selector=select)
            else:
                raise ValueError(name)
