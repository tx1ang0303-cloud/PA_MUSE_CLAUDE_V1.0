"""Peer votes from the other panel and joint reranking on matching earlier dates."""

import hashlib
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from channel82_run import record
from compare import export, loadcsv
from early83_run import archives_for
from failure85_verify import verify_account
from floor72_run import STANDARD
from peers86_signal import (
    ARMS,
    EXCLUDED,
    Universe,
    check,
    concentration,
    generate,
    scan,
    simulate,
    votes,
)
from peers86_verify import cash, inspect, verify
from trend70_data import LAST, RECENT, START, date
from value75_panel import panel, rank
from verify_minute import require
from wave71_audit import close
from wave71_rank import DAY


def other(u, data, specs, first):
    times = defaultdict(set)
    for p in u.parents:
        times[p.m].update((p.t, p.t - DAY))
    lookup = {True: defaultdict(list), False: defaultdict(list)}
    peer = []
    for s in sorted(data):
        if s in EXCLUDED:
            continue
        m = specs[s]["market"]
        for z in scan(s, data[s][0], times[m]):
            peer.append(z)
            lookup[s in first][m, z.t, z.side].append(z)
    alternate = Universe(
        u.parents,
        {(p.s, p.t): votes(p, lookup[p.s not in first]) for p in u.parents},
        peer,
    )
    by = inspect(alternate, data, specs, [asdict(z) for z in peer])
    panels = {
        k: {dt: [v for v in zs if (v[0] in first) == k] for dt, zs in by.items()}
        for k in (True, False)
    }
    out = []
    choices = {arm: {(p.s, p.t) for p in alternate.choose(arm)} for arm in ARMS}
    for u0 in u.parents:
        k = (u0.s, u0.t)
        row = alternate.labels[k]
        leader = u0.s in first
        voters = defaultdict(list, panels[not leader])
        expected = verify(
            u0, {x: str(v) for x, v in (asdict(u0) | row).items()}, voters
        )
        own = votes(u0, lookup[leader])
        out.append(
            dict(
                s=u0.s,
                t=u0.t,
                m=u0.m,
                side=u0.side,
                first=int(leader),
                local=own["own"],
                regular=u.labels[k]["own"],
                **row,
            )
        )
        require(all((a in expected) == (k in choices[a]) for a in ARMS))
    return alternate, out


def rows(x):
    return {k: str(v) for k, v in x.items()}


def evaluate(tabs, source, pool, w, lo, hi, data, specs, u, compare):
    rates = {s: dict(f) for s, (_, f) in data.items()}
    for mode, kw in STANDARD.items():
        for arm in ARMS:
            key = {
                "pool": pool,
                "window": w,
                "mode": mode,
                "arm": arm,
                "entry_rule": "drive",
                "panel": source,
            }
            plans = u.choose(arm)
            b = simulate(plans, data, specs, rates, arm, lo, hi, kw)
            record(tabs, key, b, data, lo, hi)
            book = tabs["accounts"][-1]
            book.update(
                **concentration(b.trades), start_date=date(lo), last_date=date(hi - 1)
            )
            journal = [rows(r) for r in b.log]
            z = [rows(dict(r, arm=arm)) for r in b.trades]
            verify_account(
                rows(book),
                z,
                journal,
                {(p.s, p.t): p for p in plans},
                specs,
                data,
                mode,
                kw,
                hi,
                {},
            )
            cash(rows(book), z)
            if w in ("full", "recent") and arm in ("guard", "clock"):
                old = compare[pool, w, mode, arm]
                for field in (
                    "net",
                    "dd",
                    "back",
                    "fills",
                    "exday",
                    "replaced",
                    "slots",
                ):
                    close(float(old[field]), book[field])


def main(parent, src, dest):
    check()
    require(
        hashlib.sha256(
            Path(__file__)
            .with_name("peers86_extra.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "758606804f8abf0b47054909a3713d2a8a8b0af84f1b7d79c2d4a9485818d5b7"
    )
    dest.mkdir()
    compare = {
        (r["pool"], r["window"], r["mode"], r["arm"]): r
        for r in loadcsv(src / "accounts.csv")
    }
    tabs = defaultdict(list)
    a, b = parent / "raw/baseline", parent / "raw/outside"
    x, xs, xa = panel(a, b, "original")
    y, ys, ya = panel(a, b, "outside")
    merged = x | y
    specs = xs | ys
    first = set(x)
    require(first.isdisjoint(y))
    for pool, d, ranking in (
        ("original", x, xa),
        ("outside", y, ya),
        ("joint", merged, rank(merged, specs)),
    ):
        u = generate(d, specs, ranking, START, LAST)
        test, features = other(u, merged, specs, first)
        for w, lo in (("full", START), ("recent", RECENT)):
            tabs["signals"].extend(
                dict(pool=pool, window=w, **r) for r in features if r["t"] >= lo
            )
            evaluate(
                tabs,
                "cross",
                pool,
                w,
                lo,
                LAST,
                d,
                specs,
                test.between(lo, LAST),
                compare,
            )
        print(pool, flush=True)
    primary = {
        k: (d, lo, hi) for k, d, _, lo, hi in archives_for(parent, xs, "original")
    }
    slices = []
    for w, d, _, lo, hi in archives_for(parent, ys, "outside"):
        m, start, stop = primary[w]
        require(start == lo and stop == hi and set(m).isdisjoint(d))
        slices.append((lo, hi))
        combined = m | d
        u = generate(combined, specs, rank(combined, specs), lo, hi)
        test, features = other(u, combined, specs, first)
        tabs["signals"].extend(dict(pool="joint", window=w, **r) for r in features)
        for tag, choices in (("regular", u), ("cross", test)):
            evaluate(tabs, tag, "joint", w, lo, hi, combined, specs, choices, compare)
        print(w, len(combined), flush=True)
    require(
        len(slices) == 10
        and all(
            previous[1] <= current[0]
            for previous, current in zip(sorted(slices), sorted(slices)[1:])
        )
    )
    for key, z in tabs.items():
        export(dest / (key + ".csv"), z)
    print({k: len(v) for k, v in tabs.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
