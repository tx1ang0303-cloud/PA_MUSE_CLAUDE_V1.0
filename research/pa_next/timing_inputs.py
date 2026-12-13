"""Reconstruct original decisions, attach verified additional minute windows only."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from chain_study import load
from compare import export, loadcsv
from liquid_study import limit
from timing import POLICIES, propose
from verify_minute import require, same


def hit(q, z):
    good = (z[:, 5] > 0) & (z[:, 2] >= q.entry if q.side == 1 else z[:, 3] <= q.entry)
    return int(z[good, 0][0]) if good.any() else 0


def choose(src, bank):
    periods, pend, events, pools = load(src, bank)
    with np.load(src / "frames.npz") as z:
        panels = dict(z)
    rows = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    selected = {m: {} for m in POLICIES}
    evidence = []
    extra = []
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for p in pools["focus"][0]:
            s, k, y = p.symbol, p.key, periods[p.key]
            b = panels[y + "_" + s]
            a, f = tape.prices(y, s)
            i, j = a[:, 0].searchsorted([p.end, p.expiry])
            require(np.array_equal(a[i:j, 0], np.arange(p.end, p.expiry, 60)))
            same(limit(a, p.end), pools["focus"][1][k])
            choices, r = propose(
                p,
                b[b[:, 0].searchsorted(p.extreme_end)],
                a[i - 15 : i],
                float(tape.meta[s]["tickSz"]),
                owner="system",
            )
            evidence.append(r)
            probes = set()
            for m, q in choices.items():
                selected[m][k] = q
                if q != p and hit(q, a[i:j]):
                    probes.add(q.entry)
            if probes:
                extra.append(
                    (
                        p,
                        y,
                        [q for q in choices.values() if q.entry in probes],
                        rows[k],
                        f,
                    )
                )
    return selected, evidence, extra


def merge(src, bank, add, out, *, follow=False):
    if follow:
        from follow_inputs import choose as deferred

        _, evidence, requests = deferred(src, bank)
    else:
        _, evidence, requests = choose(src, bank)
    with np.load(add) as z:
        require(set(z.files) == {p.key for p, *_ in requests})
        with np.load(src / "minutes.npz") as f:
            base = dict(f)
        more = {}
        for p, y, _, _, f in requests:
            path = z[p.key]
            tag = y + "_" + p.symbol
            joined = base[tag]
            require(
                len(path) >= 30
                and path[0, 0] == p.end - 900
                and path[-1, 0] < p.end + 74 * 3600
                and path.shape[1] == 6
            )
            require(np.isfinite(path).all() and (np.diff(path[:, 0]) == 60).all())
            t, o, h, l, c, v = path.T
            require(
                (
                    (v >= 0)
                    & (l > 0)
                    & (h >= np.maximum(o, c))
                    & (l <= np.minimum(o, c))
                ).all()
            )
            i, j = joined[:, 0].searchsorted([t[0], t[-1] + 60])
            old = joined[i:j]
            require(
                len(old) >= 30 and np.array_equal(old, path[t.searchsorted(old[:, 0])])
            )
            # All expected funding observations retained through the extended path.
            require(len(f) > 0 and f[0, 0] <= p.end and f[-1, 0] + 28800 > t[-1])
            local = f[(f[:, 0] >= p.end - 28800) & (f[:, 0] <= t[-1])]
            if y == "historic":
                from entry_sources import BEGIN, END

                # An off-hour payment is kept in the minute actually recorded.
                # Check each settlement slot, never move a charge to an earlier time.
                require(
                    np.array_equal(
                        f[:, 0] // 28800, np.arange(BEGIN, END, 28800) // 28800
                    )
                )
            else:
                require(len(local) > 0 and (np.diff(local[:, 0]) <= 28800).all())
            more.setdefault(tag, []).append(path)
        for tag in more:
            z0 = np.unique(np.concatenate([base[tag], *more[tag]]), axis=0)
            require((np.diff(z0[:, 0]) > 0).all())
            base[tag] = z0
    out.mkdir()
    np.savez(out / "minutes.npz", **base)
    for name in ("plans.csv", "specs.json", "frames.npz", "catalog.csv"):
        (out / name).write_bytes((src / name).read_bytes())
    export(out / "decisions.csv", evidence)
    print("added windows", len(requests), "eligible", len(evidence))


if __name__ == "__main__":
    import sys

    merge(*map(Path, sys.argv[1:]))
