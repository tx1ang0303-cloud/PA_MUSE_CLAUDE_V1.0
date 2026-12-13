"""Build pending and fill ledgers from one complete pre-decision population."""

import json
from dataclasses import asdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive import TZ
from balance_study import StudyTape
from chain_study import load
from compare import export, loadcsv
from edge_study import flows
from legs_inputs import rates
from lock_sample import legs
from regime_study import replay
from stage_verify import path
from timing import POLICIES
from timing_inputs import choose, hit
from verify_minute import require
from window_order import Pending


def build(src, bank, out, *, follow=False):
    rows = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    periods, prior, events, pools = load(src, bank)
    if follow:
        from follow import EXTRA
        from follow_inputs import choose as deferred

        selected, evidence, _ = deferred(src, bank)
        proofs = {r["key"]: r for r in evidence}
    else:
        selected, evidence, _ = choose(src, bank)
    sample = []
    all_events = {}
    history = {}
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for policy, plans in selected.items():
            trades = {}
            pending = {}
            for k, p in plans.items():
                r = rows[k]
                s, y = p.symbol, periods[k]
                a, f = tape.prices(y, s)
                i, j = a[:, 0].searchsorted([p.end, p.expiry])
                z = a[i:j]
                t = proofs[k][policy + "_hit"] if follow else hit(p, z)
                release = t + 60 if t else p.expiry
                opp = np.flatnonzero(
                    (z[:, 5] > 0)
                    & (z[:, 0] < release)
                    & (z[:, 3] <= p.stop if p.side == 1 else z[:, 2] >= p.stop)
                )
                adverse = int(z[opp[0], 0]) if len(opp) else 0
                item = Pending(
                    proofs[k][policy + "_reason"]
                    if follow
                    else ("trigger" if t else "expired"),
                    release,
                    proofs[k][policy + "_cap"] if follow else pools["focus"][1][k],
                    0,
                    t,
                    adverse,
                )
                if policy == "focus":
                    require(item == prior[k])
                pending[k] = asdict(item)
                if not t:
                    continue
                e = replay(
                    p,
                    r,
                    tape.meta,
                    {s} if r["cohort"] == "D" else set(),
                    a,
                    rates(f, p.end),
                    rule="reserve",
                    overlay="staged",
                    not_before=proofs[k][policy + "_arm"]
                    if follow and policy != "focus"
                    else None,
                    net_guard=EXTRA[policy][1] if follow and policy in EXTRA else None,
                )
                if policy == "focus":
                    require(e == events["staged"].get(k))
                if e is None:
                    continue
                require(
                    e["entry_time"] == t
                    and e["missing"] == 0
                    and e["exit_end"] <= f[-1, 0] + 28800
                )
                path(dict(flows(e), qty=1, net=e["net_r"] * e["unit"]), a, f, 1.0)
                trades[k] = e
                if p.market != "stock":
                    continue
                for leg, stamp, px, kind in legs(e):
                    b = a[a[:, 0].searchsorted(stamp)]
                    require(b[0] == stamp and b[5] > 0)
                    sample.append(
                        dict(
                            key=k,
                            rule=policy,
                            leg=leg,
                            symbol=s,
                            time=stamp,
                            kind=kind,
                            px=px,
                            op=b[1],
                            high=b[2],
                            low=b[3],
                            close=b[4],
                            turnover=b[5],
                            signal_trigger=p.entry,
                            trades_day=datetime.fromtimestamp(stamp, TZ)
                            .date()
                            .isoformat(),
                            book_day=datetime.fromtimestamp(stamp, timezone.utc)
                            .date()
                            .isoformat(),
                        )
                    )
            all_events[policy] = trades
            history[policy] = pending
            print(
                policy,
                len(plans),
                sum(v["reason"] == "trigger" for v in pending.values()),
                len(trades),
                flush=True,
            )
    out.mkdir()
    for name, table in [("events", all_events), ("pending", history)]:
        (out / (name + ".json")).write_text(json.dumps(table, allow_nan=False))
    export(out / "sample.csv", sample)
    export(out / "decisions.csv", evidence)
    require(
        (out / "decisions.csv").read_bytes() == (src / "decisions.csv").read_bytes()
    )


def prepared(src, bank, folder, *, follow=False):
    if follow:
        from follow import POLICIES as labels
        from follow_inputs import choose as deferred

        picks, _, _ = deferred(src, bank)
    else:
        labels = POLICIES
        picks, _, _ = choose(src, bank)
    events = json.loads((folder / "events.json").read_text())
    slots = json.loads((folder / "pending.json").read_text())
    require(set(events) == set(slots) == set(picks) == set(labels))
    pending = {p: {k: Pending(**v) for k, v in z.items()} for p, z in slots.items()}
    for p in picks:
        require(events[p].keys() <= pending[p].keys() == picks[p].keys())
    return picks, events, pending


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "run":
        from entry_study import simulate

        src, bank, folder, out, *shots = map(Path, sys.argv[2:])
        require(len(shots) <= 1)
        simulate(src, bank, out, timing=folder, depth=shots[0] if shots else None)
    else:
        build(*map(Path, sys.argv[1:]))
