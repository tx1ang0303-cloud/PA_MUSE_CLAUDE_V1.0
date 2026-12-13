"""Independent session chronology, execution clocks, account selection and paired differences."""

import hashlib
import json
import sys
from decimal import Decimal as D
from functools import lru_cache
from math import ceil, floor, fsum
from pathlib import Path

import numpy as np

from account import amounts
from analog_study import account
from balance_study import StudyTape
from chain_cash import postings
from compare import export, loadcsv
from edge_budget import ceilings
from follow_verify import guard
from path_verify import accounts, recheck
from session_setup import signals
from session_study import (
    MODES,
    QUEUE,
    RULES,
    SAMPLES,
    WINDOWS,
    baseline,
    build,
    select,
    starts,
)
from verify_minute import require, same


def num(x):
    return D(str(x))


def price_test(r, x, tick):
    # Recreate previous sessions by going backwards from the timestamp.
    t = int(r["end"])
    d = int(r["side"])
    x = x[: x[:, 0].searchsorted(t, side="right")]
    stock = r["market"] == "stock"
    days = x[:, 7] if stock else (x[:, 0] + 28799) // 86400
    ids = np.unique(days)[-3:]
    require(len(ids) == 3 and x[-1, 0] == t)
    a, b, z = [x[days == i] for i in ids]
    for v in a, b:
        require(
            (len(v) in (7, 13) and v[-1, 0] == v[-1, 7] + 900) if stock else len(v) == 6
        )
    full = np.vstack((a, b, z))
    require(min(full[:, 5]) > 0 and np.all(np.diff(full[:, 6]) == 1))
    require(
        len(z) == int(r["index"])
        and int(r["day_b"]) == b[-1, 0] < z[0, 0]
        and int(r["day_a"]) == a[-1, 0]
    )
    require(
        (t + 3600 <= z[0, 7])
        if stock
        else (len(z) < 6 and max(np.diff(full[:, 0])) == 14400)
    )
    k = 2 if d > 0 else 3
    q = 5 - k
    peak = max(d * num(v) for v in b[:, k])
    support = min(d * num(v) for v in b[:, q])
    old = max(d * num(v) for v in a[:, k])
    back = min(d * num(v) for v in a[:, q])
    o, h, l, c = (d * num(z[-1, j]) for j in (1, k, q, 4))
    require(c > o and c * 2 >= h + l)
    level = d * num(r["edge"])
    require(all(d * num(v) > level for v in z[:-1, q]))
    before = d * num(b[-1, 4])
    open_b = d * num(b[0, 1])
    if r["family"] == "hold":
        require(level == old and before > max(old, open_b) and l <= level < min(o, c))
        first, last = peak, 2 * peak - level
    else:
        require(l < level == support < c < peak)
        require((r["family"] == "counter") == (before < min(back, open_b)))
        first, last = (peak + support) / 2, peak
    step = num(tick)
    for field, want in {
        "entry": ceil(h / step) + 1,
        "stop": floor(l / step) - 1,
        "partial": floor(first / step),
        "target": floor(last / step),
    }.items():
        require(num(r[field]) == want * step * d)
    require(
        d * (num(r["entry"]) - num(r["stop"]))
        >= D(".0042") * (num(r["entry"]) + num(r["stop"]))
    )


def sources(src, root, tape, data, out):
    rows = loadcsv(src / "signals.csv")
    expected = signals(src)
    require(
        rows
        == [{k: "" if v is None else str(v) for k, v in r.items()} for r in expected]
    )
    with np.load(src / "frames.npz") as f:
        frames = dict(f)
    mismatches = []
    intervals = []
    for r in rows:
        k, s, n = r["key"], r["symbol"], r["period"]
        t = int(r["end"])
        x = frames[n + "_" + s]
        price_test(r, x, tape.meta[s]["tickSz"])
        if int(r["coverage"]) == 0:
            require(k not in data.plans and n == "new")
            continue
        y = x[x[:, 0].searchsorted(t)]
        a, f = tape.prices(n, s)
        end = min(t + 259200, int(r["exit_by"] or t + 259200))
        z = a[slice(*a[:, 0].searchsorted([t - 900, end + 60]))]
        require(np.array_equal(z[:, 0], np.arange(t - 900, end + 60, 60)))
        w = z[:15]
        if w[-1, 4] != y[4] or w[:, 2].max() > y[2] or w[:, 3].min() < y[3]:
            mismatches.append(
                dict(
                    key=k,
                    signal_close=y[4],
                    minute_close=w[-1, 4],
                    signal_high=y[2],
                    minute_high=max(w[:, 2]),
                    signal_low=y[3],
                    minute_low=min(w[:, 3]),
                    eligible=int(k in data.plans),
                    filled=int(k in data.events["plain"]),
                )
            )
        stamps = np.r_[t, f[(f[:, 0] > t) & (f[:, 0] <= end), 0], end]
        for i in np.flatnonzero(np.diff(stamps) > 28800):
            latest = max(
                [e[k]["exit_end"] for e in data.events.values() if k in e] + [0]
            )
            require(latest <= stamps[i] + 28800)
            intervals.append(
                dict(key=k, start=int(stamps[i]), end=int(stamps[i + 1]), latest=latest)
            )
    export(out / "price_conflicts.csv", mismatches)
    export(out / "rate_intervals.csv", intervals)
    frozen = json.loads((root / "evidence/events.json").read_text())
    require(
        data.events == frozen
        and list(data.table.values()) == loadcsv(root / "evidence/plans.csv")
    )
    logged = loadcsv(root / "evidence/clocks.csv")
    require(
        len(logged)
        == len(data.plans) * len(MODES)
        == len({(r["key"], r["mode"]) for r in logged})
    )
    for v in logged:
        k, m = v["key"], v["mode"]
        p = data.plans[k]
        tick = tape.meta[p.symbol]["tickSz"]
        arm, t, why, cap, fill = recheck(
            p, data.windows[k], "zero" if m == "zero" else "plain", tick
        )
        require(
            arm == p.end == int(v["arm"])
            and t == int(v["hit"])
            and why == v["reason"]
            and fill == bool(int(v["fill"])) == (k in frozen[m])
        )
        same(v["cap"], cap)
        require(int(v["release"]) == (t + 60 if t else p.expiry))
        if fill:
            a, f = tape.prices(data.series[k], p.symbol)
            e = frozen[m][k]
            require(
                e["initial_stop"] == p.stop
                and e["half"] == p.partial
                and e["target"] == p.target
                and e["entry_time"] == t
            )
            raw = num(p.entry) * (1 + p.side * D(".0005")) / num(tick)
            price = (
                num(p.entry)
                if m == "zero"
                else num(tick) * (floor(raw) if p.side > 0 else ceil(raw))
            )
            same(price, e["entry"])
            same(
                fsum(z for _, _, z in postings(dict(e, qty=1), a, f, 1, 14)),
                e["stress_r"] * e["unit"],
            )
            if m == "early":
                guard(p, e, a, f, float(tick), "trail")
    print(
        "source audit",
        len(rows),
        len(logged),
        len(mismatches),
        len({x["key"] for x in intervals}),
        flush=True,
    )


def admissions(n, tape, db, root, out):
    view = select(db, n, "aligned")
    examined = {}

    def observe(t, block, held, cash, cap):
        before = ceilings(block, held, db.caps, cash)
        for p in block:
            sizing = lambda val: amounts(p, tape.meta[p.symbol], cash, notional=val)
            examined[p.key] = dict(
                cash=cash,
                used=len(held),
                before=before[p.key],
                limit=cap[p.key],
                pre_allowed=int(bool(sizing(before[p.key]))),
                can_split=int(bool(sizing(cap[p.key]))),
            )

    trades, orders, _, _, _, _ = account(
        db, tape, view, 14, WINDOWS[n][0], observe=observe
    )
    require(
        [r["key"] for r in trades]
        == [r["key"] for r in loadcsv(root / n / "aligned_14_trades.csv")]
    )
    chosen = {r["key"] for r in orders}
    rows = []
    for p in view.seq:
        k = p.key
        e = view.entries.get(k)
        obs = examined.get(k)
        why = (
            "daily"
            if obs is None
            else "below"
            if not obs["pre_allowed"]
            else "floor"
            if not obs["can_split"]
            else "competition"
            if k not in chosen
            else "fill"
            if e
            else "not_filled"
        )
        require((why in ("fill", "not_filled")) == (k in chosen))
        rows.append(
            dict(
                key=k,
                market=p.market,
                family=db.table[k]["family"],
                reason=why,
                triggered=int(bool(e)),
                unit_net=e["stress_r"] if e else 0,
                **(
                    obs
                    or dict(
                        cash="",
                        used="",
                        before="",
                        limit="",
                        pre_allowed="",
                        can_split="",
                    )
                ),
            )
        )
    require(sum(x["reason"] == "fill" for x in rows) == len(trades))
    export(out / (n + "_admission.csv"), rows)
    req = root / (n + "_queue")
    contrasts = []
    for label in QUEUE:
        fills = {
            (r["seed"], r["mode"], r["key"]): float(r["net"])
            for r in loadcsv(req / (label + "_fills.csv"))
        }
        for r in loadcsv(req / (label + "_requests.csv")):
            if r["outcome"] != "confirmed":
                continue
            old = fills.get((r["seed"], "fifo", r["old"]))
            new = fills.get((r["seed"], "swap", r["new"]))
            contrasts.append(dict(label=label, **r, old_fill=old, new_fill=new))
    export(out / (n + "_confirmed.csv"), contrasts)


def market_view(db, period, market):
    v = select(db, period, "aligned")
    v.seq = [p for p in v.seq if p.market == market]
    v.entries = {p.key: v.entries[p.key] for p in v.seq if p.key in v.entries}
    return v


def diagnostic(src, tape, data, out, books):
    from analog_study import stock
    from path_effects import directions
    from window_costs import concentration

    directions(data, tape, out)
    if not books:
        return
    events = []
    for n in books:
        for m in ("stock", "crypto"):
            v = market_view(data, n, m)
            for bp in (7, 14, 19):
                trades, orders, _, _, risk, _ = account(
                    data, tape, v, bp, WINDOWS[n][0]
                )
                events.append(
                    dict(
                        sample=n,
                        market=m,
                        fee=bp,
                        signals=len(v.seq),
                        reserved=len(orders),
                        **concentration(trades),
                        back=risk["back"],
                    )
                )
                export(
                    out / f"{n}_{m}_{bp}_isolated.csv",
                    [
                        {
                            k: r[k]
                            for k in (
                                "key",
                                "entry_time",
                                "exit_end",
                                "qty",
                                "net",
                                "first",
                                "trim",
                                "reason",
                            )
                        }
                        for r in trades
                    ],
                )
        stock(
            tape,
            data,
            src,
            out,
            rules=("stock",),
            selector=market_view,
            modes=MODES,
            sample=n,
        )
    export(out / "isolated.csv", events)


def review(src, root):
    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("session_protocol.json")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
        == "7c25c286021a529eb5c2d9628b1b7c9cb4199f7616143bb3fc855e698e2fdb5c"
    )
    out = root / "audit"
    out.mkdir()
    revised = (src / "rebuild.json").is_file()
    periods = ("past",) if revised else SAMPLES
    books = {} if revised else {"late": "stock", "transfer": "stock_transfer"}
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        data = build(tape, src)
        sources(src, root, tape, data, out)
        for n in periods:
            admissions(n, tape, data, root, out)
        from rebound_verify import audit

        audit(tape, data, root, out, periods)
        diagnostic(src, tape, data, out, books)
        if books:
            from session_queue import joint

            joint(src, tape, data, out)
        accounts(
            tape,
            data,
            root,
            out,
            periods=periods,
            books=books,
            queues=QUEUE,
            rules=RULES,
            baseline=baseline,
            select=select,
            starts=starts,
        )


if __name__ == "__main__":
    review(*map(Path, sys.argv[1:]))
