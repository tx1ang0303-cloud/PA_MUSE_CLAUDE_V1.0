"""Independent detection, point-in-time eligibility, fill attribution and placebo."""

import sys
from collections import defaultdict
from math import ceil, floor
from pathlib import Path

import numpy as np

from boost92_review import group
from channel101_data import load as side21
from climax98_data import load as side24
from compare import export
from edge93_audit import bars
from pause95_audit import leadership
from pause95_review import major, matched
from quality97_prepare import tapes
from space103_data import load as held
from space103_signal import check
from sync102_audit import strict
from sync102_data import load as third
from trend70_data import date
from value75_panel import panel
from verify_minute import require
from wave71_audit import close

NEW = ("gap", "overlap")
HOLD = ("prior20", "third24")


def levels(data, specs, lo, hi):
    # Enumerate eligible events independently using quarter rows. Do not call the scanner.
    leaders = {}
    hits = {}
    for s, (a, _) in data.items():
        market = specs[s]["market"]
        tick = float(specs[s]["tickSz"])
        for x in np.split(a, np.flatnonzero(np.diff(a[:, 0]) != 900) + 1):
            start = (-int(x[0, 0]) % 3600) // 900
            x = x[start:]
            if len(x) < 104:
                continue
            q = x[: 4 * (len(x) // 4)].reshape(-1, 4, 6)
            trade = q[:, :, 5] > 0
            valid = trade[:, -1]
            clock = q[:, 0, 0] + 3600
            for d in (1, -1):
                h = np.max(
                    np.where(trade, d * q[:, :, 2 if d == 1 else 3], -np.inf), axis=1
                )
                l = np.min(
                    np.where(trade, d * q[:, :, 3 if d == 1 else 2], np.inf), axis=1
                )
                c = d * q[:, -1, 4]
                o = d * q[np.arange(len(q)), np.argmax(trade, axis=1), 1]
                ok = valid & (h > l)
                past = np.maximum.reduce([h[k : k + len(h) - 24] for k in range(24)])
                breakout = (
                    np.flatnonzero(
                        (c[24:] > past) & (clock[24:] < hi) & (clock[24:] + 21600 >= lo)
                    )
                    + 24
                )
                for i in breakout:
                    if (
                        not ok[i - 24 : i + 1].all()
                        or 2 * (c[i] - o[i]) < h[i] - l[i]
                        or 2 * c[i] < h[i] + l[i]
                    ):
                        continue
                    b = past[i - 24]
                    for j in range(i + 1, min(i + 7, len(h))):
                        if not ok[j] or c[j] <= b:
                            break
                        if c[j] <= o[j] or 2 * c[j] < l[j] + h[j]:
                            continue
                        if np.all(l[i + 1 : j + 1] >= l[i:j]):
                            continue
                        ts = int(clock[j])
                        if ts < lo or ts >= hi:
                            break
                        dt = ts - (ts + 28800) % 86400
                        if (dt, market) not in leaders:
                            leaders[dt, market] = leadership(data, specs, dt, market)
                        info = leaders[dt, market].get(s)
                        if not info:
                            break
                        mom, pos, liq, n = info
                        if n < 8 or d * mom <= 0 or 2 * pos > n:
                            break
                        bottom = float(min(l[i + 1 : j + 1]))
                        e = round(d * (ceil(h[j] / tick - 1e-7) * tick + tick), 12)
                        stop = round(
                            d * (floor(bottom / tick + 1e-7) * tick - tick), 12
                        )
                        if (
                            min(e, stop) <= 0
                            or abs(e - stop) < e * 0.012
                            or d * (e - stop) <= 0
                        ):
                            break
                        value = (
                            ts,
                            -int(clock[i]),
                            d,
                            e,
                            stop,
                            min(l[i - 24 : i]),
                            b,
                            bottom,
                            max(h[i : j + 1]),
                            mom,
                            pos,
                            liq,
                            n,
                            (c[j] - l[j]) / (h[j] - l[j]),
                        )
                        key = s, dt
                        if key not in hits or value[:2] < hits[key][:2]:
                            hits[key] = value
                        break
    return {(s, v[0]): v for (s, _), v in hits.items()}


def verify_price(z, tick, edge):
    d = int(z["side"])
    e, stop = float(z["entry"]), float(z["stop"])
    if edge is None or edge[0] >= edge[1]:
        require(z["band"] == "unknown")
        return
    a, b, c, top = edge
    target = max(tick, round(d * floor((b - a + min(c, b)) / tick + 1e-7) * tick, 12))
    fill = e + d * e * 0.0005
    x = stop - d * stop * 0.0005
    reward = d * (target - fill) - 0.0019 * (fill + target)
    loss = d * (fill - x) + 0.0019 * (fill + x)
    for key, v in dict(
        base=d * a,
        barrier=d * b,
        test=d * c,
        objective=target,
        favorable=d * top,
        net_r=reward / loss,
    ).items():
        close(float(z[key]), v)
    if d * target <= top or d * (target - e) <= 0:
        require(z["band"] == "spent")
    else:
        require(z["band"] == ("thin" if reward < loss else "clear"))


def verify_proposal(z, x, spec, hit, hi):
    ts = int(z["t"])
    t = int(z["origin"])
    d = int(z["side"])
    tick = float(spec["tickSz"])
    require(int(z["initial"]) == ts and ts == int(z["listed"]))
    if z["source"] in NEW:
        stamp, negative, side, e, stop, a, b, c, high, mom, pos, liq, n, loc = hit
        require(stamp == ts and -negative == t and d == side)
        require(z["source"] == ("gap" if c > b else "overlap"))
        require(
            (pos, liq, n) == tuple(int(z[k]) for k in ("rank", "liquidity", "count"))
        )
        for k, v in dict(
            entry=e,
            stop=stop,
            level=d * b,
            momentum=mom,
            score=abs(mom) + (n - pos) / (n - 1) + loc,
        ).items():
            close(float(z[k]), v)
        edge = a, b, c, high
    else:
        prev = bars(x, t - 100800, t - 14400)
        wave = bars(x, t - 14400, ts)
        level = d * float(z["level"])
        if (
            len(prev) != 96
            or len(wave) * 900 != ts - t + 14400
            or any(not any(b[:, 5] > 0) for b in np.split(prev, 6))
            or not any(wave[:, 5] > 0)
        ):
            edge = None
        else:
            edge = (
                min(d * prev[prev[:, 5] > 0, 3 if d > 0 else 2]),
                level,
                level,
                max(d * wave[wave[:, 5] > 0, 2 if d > 0 else 3]),
            )
    verify_price(z, tick, edge)
    submit = ts
    if z["mode"] == "delay":
        q = bars(x, ts, ts + 900)
        touched = (
            len(q)
            and q[0, 5] > 0
            and (
                d * q[0, 2 if d > 0 else 3] >= d * float(z["entry"])
                or d * q[0, 3 if d > 0 else 2] <= d * float(z["stop"])
            )
        )
        submit = 0 if not len(q) or ts + 900 >= hi or touched else ts + 900
    require(int(z["submit"]) == submit)


def wanted(seq, arm):
    result = {}
    for z in seq:
        new = z["source"] in NEW
        if new:
            if arm not in ("raw", z["source"]) and not (
                arm in ("paid", "plus", "swap")
                and z["source"] == "gap"
                and z["band"] == "clear"
            ):
                continue
        elif arm not in ("base", "plus"):
            if arm in ("spare", "swap"):
                if z["band"] == "spent":
                    continue
            elif arm not in ("spent", "clear") or arm != z["band"]:
                continue
        k = (z["s"], z["submit"])
        if int(z["submit"]) and (k not in result or not new):
            result[k] = z
    return result


def placebo(seq, head):
    # Independent random removals of the same number of actual fills per market and direction.
    rng = np.random.default_rng(103)
    sims = np.zeros(10000)
    actual = 0.0
    removed = 0
    for m in ("crypto", "stock"):
        for side in ("-1", "1"):
            g = [x for x in seq if x["market"] == m and x["side"] == side]
            values = np.array([float(x["net"]) for x in g])
            bad = [float(x["net"]) for x in g if x["band"] == "spent"]
            actual -= sum(bad)
            removed += len(bad)
            if bad:
                sims -= np.array(
                    [
                        rng.choice(values, len(bad), replace=False).sum()
                        for _ in range(10000)
                    ]
                )
    low, mid, high = np.quantile(sims, [0.025, 0.5, 0.975])
    return head | dict(
        n=len(seq),
        removed=removed,
        fixed=actual,
        lo=low,
        median=mid,
        hi=high,
        tail=np.mean(sims >= actual - 1e-9),
    )


def main(parent, folder, inputs, src, dest):
    check()
    data, specs = tapes(parent, folder)
    data["side21"] = side21(folder / "side21")
    data["side24"] = side24(folder / "side24")
    data["third23"] = third(folder / "third23")
    for p in HOLD:
        data[p] = held(folder / p)
    for p in ("original", "outside"):
        data[p] = panel(parent / "raw/baseline", parent / "raw/outside", p)[0]
    plans = group(src, "eligibility")
    seeds = group(inputs, "signals")
    bounds = group(inputs, "windows")
    ds = group(src, "decisions")
    trades = group(src, "trades")
    pairs = group(src, "pairs")
    results = group(src, "accounts")
    cache = {}
    rv = []
    dist = []
    changes = []
    controls = []
    notes = []
    for k, rows in results.items():
        p, w, m, arm = k
        key = (*k[:3], "bank")
        ref = (*k[:3], "base")
        hd = dict(zip(("pool", "window", "mode", "arm"), k))
        ws = bounds[key][0]
        lo, hi = int(ws["lo"]), int(ws["hi"])
        pool = w if p == "paired" else p
        feed = data[pool]
        if pool not in cache:
            span = [
                v[0]
                for key0, v in bounds.items()
                if key0[0] == p and (p != "paired" or key0[1] == w)
            ]
            cache[pool] = levels(
                feed,
                specs,
                min(int(z["lo"]) for z in span),
                max(int(z["hi"]) for z in span),
            )
        seq = plans[*k[:3], "input"]
        if arm == "base":
            ordinary = [z for z in seq if z["source"] not in NEW]
            old = seeds[p, w, "base", "bank"]
            require(len(ordinary) == len(old))
            for z, q in zip(ordinary, old, strict=True):
                require(
                    all(
                        z[j] == q[j]
                        for j in (
                            "s",
                            "entry",
                            "stop",
                            "side",
                            "t",
                            "origin",
                            "source",
                            "initial",
                            "score",
                        )
                    )
                )
            seen = {(z["s"], int(z["t"])) for z in seq if z["source"] in NEW}
            require(seen == {x for x in cache[pool] if lo <= x[1] < hi})
            for z in seq:
                s = z["s"]
                verify_proposal(
                    z, feed[s][0], specs[s], cache[pool].get((s, int(z["t"]))), hi
                )
        use = wanted(seq, arm)
        actual = {(r["s"], r["t"]): r for r in ds[k]}
        require(len(actual) == len(ds[k]) == len(use) and set(use) == set(actual))
        for idx, q in actual.items():
            require(use[idx]["source"] == q["source"])
            close(float(use[idx]["score"]), float(q["score"]))
        acct = rows[0]
        pair = pairs[k][0]
        prior = results[ref][0]
        ts = trades[k]
        byband = defaultdict(list)
        notes1 = []
        for z in ts:
            o = use[z["s"], z["t"]]
            require(z["source"] == o["source"] and z["initial"] == o["t"])
            band = o["band"]
            low = int(z["profit"]) and float(z["net"]) < float(z["half_net"]) - 1e-8
            record = hd | dict(
                s=z["s"],
                market=z["m"],
                side=z["side"],
                t=z["t"],
                start=z["start"],
                end=z["end"],
                kind=z["source"],
                band=band,
                goal=o["objective"],
                room=o["net_r"],
                be=int(bool(int(z["be"]))),
                tp=int(bool(int(z["tp"]))),
                paid=int(z["profit"]),
                partial=z["half_net"],
                under=int(low),
                net=float(z["net"]),
                peak=float(z["peak"]),
                back=float(z["back"]),
            )
            notes1.append(record)
            byband[band, z["m"]].append(record)
        notes.extend(notes1)
        close(float(acct["net"]), sum(r["net"] for r in notes1))
        require(int(acct["shortfall"]) == sum(r["under"] for r in notes1))
        for (band, market), rs in sorted(byband.items()):
            dist.append(
                hd
                | dict(
                    market=market,
                    band=band,
                    n=len(rs),
                    wins=sum(r["net"] > 0 for r in rs),
                    **{
                        j: sum(r[j] for r in rs)
                        for j in ("be", "tp", "paid", "under", "net", "back", "peak")
                    },
                )
            )
        if arm == "base" and (
            (p == "joint" and w in ("full", "recent")) or (p in HOLD and w == "year")
        ):
            controls.append(placebo(notes1, hd))
        a, b = matched(trades[ref]), matched(ts)
        for i in sorted(set(a) | set(b)):
            x, y = a.get(i), b.get(i)
            before = float(x["net"]) if x else 0.0
            after = float(y["net"]) if y else 0.0
            if abs(before - after) < 1e-9 and x and y:
                continue
            r = x or y
            changes.append(
                hd
                | dict(
                    s=r["s"],
                    start=r["start"],
                    date=date(int(r["start"])),
                    market=r["m"],
                    source=r["source"],
                    kind="both" if x and y else "added" if y else "lost",
                    before=before,
                    after=after,
                    diff=after - before,
                )
            )
        primary = major(p, w, m) or (
            p in ("side21", "side23", "side24", "third23") and m in ("base", "stress")
        )
        external = p in HOLD and m in ("base", "stress")
        rv.append(
            acct
            | pair
            | dict(
                major=int(primary),
                external=int(external),
                test=strict(acct, prior, pair),
            )
        )
    require(len(rv) == 1590)
    dest.mkdir()
    for n, rows in (
        ("review", rv),
        ("bands", dist),
        ("changes", changes),
        ("fills", notes),
        ("placebo", controls),
    ):
        export(dest / (n + ".csv"), rows)
    print(
        "accounts, candidates, trades, independent scans",
        len(rv),
        sum(map(len, plans.values())),
        len(notes),
        sum(map(len, cache.values())),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
