"""Rebuild every book decision. Reference implementation using hourly dictionaries."""

import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cluster89_post as post
from cluster89_engine import ARMS, source
from compare import export
from trend70_account import size
from trend70_run import PERIODS
from triangle88_extra import split
from triangle88_run import panels
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close


class Oracle:
    def __init__(self, raw):
        self.raw = raw
        self.bars = {}
        self.pairs = {}

    def hour(self, s, t):
        if (s, t) not in self.bars:
            a = self.raw[s][0]
            left = t - 169 * 3600
            i, j = a[:, 0].searchsorted([left, t])
            rows = a[i:j]
            hour = {}
            for k, z in enumerate(rows):
                x = int(z[0]) + 900
                if x % 3600 or k < 4:
                    continue
                earlier = rows[k - 4]
                if int(earlier[0]) + 4500 != x:
                    continue
                if min(earlier[5], z[5], earlier[4], z[4]) <= 0:
                    continue
                hour[x] = float(z[4]) / float(earlier[4]) - 1
            self.bars[s, t] = hour
        return self.bars[s, t]

    def validate(self, p, q, z):
        t = p.t
        i, j = sorted((p.s, q.s))
        if (i, j, t) not in self.pairs:
            u, v = self.hour(i, t), self.hour(j, t)
            times = sorted(u.keys() & v.keys())
            x = [u[k] for k in times]
            y = [v[k] for k in times]
            ok = i != j and len(times) >= 48 and len(set(x)) > 1 and len(set(y)) > 1
            value = statistics.correlation(x, y) if ok else None
            self.pairs[i, j, t] = (len(times) if i != j else 0, value)
        n, value = self.pairs[i, j, t]
        require(n == z["n"])
        if value is None:
            require(z["rho"] is None)
        else:
            close(value * p.side * q.side, z["rho"])
        common = p.m == q.m
        require(
            z["link"]
            == (
                i != j and (common if value is None else value * p.side * q.side >= 0.7)
            )
        )
        require(
            z["batch"] == (common and t == q.t)
            and z["side"] == (common and p.side == q.side)
        )


def audit_mark(t, r, z, d, kw):
    start = int(r["start"])
    require(start < t < int(r["end"]))
    a, f = d
    e = float(r["fill"])
    side = int(r["side"])
    u = float(r["u"])
    cut = int(r["part"])
    fee = kw.get("fee", 14) / 10000
    slip = kw.get("slip", 0) / 10000

    def last(ts):
        j = a[:, 0].searchsorted(ts) - 1
        while j >= 0 and a[j, 5] <= 0:
            j -= 1
        require(j >= 0 and start <= a[j, 0] < ts)
        return a[j, 4]

    i, j = f[:, 0].searchsorted([start + 1, t])
    carry = sum(
        side * rate * u * last(ts) * (0.5 if 0 < cut <= ts else 1)
        for ts, rate in f[i:j]
    )

    def net(v):
        exit_px = (float(r["partial"]) + v) / 2 if 0 < cut <= t else v
        return u * (side * (exit_px - e) - fee * (exit_px + e)) - carry

    mark = net(last(t))
    planned = net(z["stop"] * (1 - side * slip))
    close(z["mark"], mark)
    close(z["planned"], planned)
    require(side * (z["stop"] - float(r["stop"])) >= -1e-8)
    require(side * (float(r["floor"]) - z["stop"]) >= -1e-8)
    be = 0 < int(r["be"]) <= t
    require(be == bool(z["be"]))
    if abs(mark) > 1e-9:
        require(z["red"] == (mark < 0))
    if abs(planned) > 1e-9:
        require(z["locked"] == (be and not z["due"] and planned >= 0))


def eligible(mode, rows, seed):
    n = sum(q["link"] for q in rows)
    if mode in ("clock_pair", "confirm_pair", "pair"):
        return n < 2
    if mode == "alone":
        return not n
    if mode == "together":
        return bool(n or seed)
    if mode in ("side", "batch"):
        return sum(q[mode] for q in rows) < 2
    if mode == "loss":
        return not any(q["red"] for q in rows if q["link"])
    if mode == "protected":
        return n - sum(q["locked"] and q["link"] for q in rows) < 2
    return True


def audit_choice(arm, v, p, st, seed, info):
    code = v["verdict"]
    if code == "paused":
        return None
    if p.s in st and st[p.s]["filled"]:
        require(code == "held")
        return None
    options = []
    for target in (None, *st):
        if p.s in st and target != p.s:
            continue
        if target is not None and st[target]["filled"]:
            continue
        left = [r for s, r in st.items() if s != target]
        if len(left) < 5 and eligible(arm, left, seed):
            options.append(
                (
                    target is not None,
                    0 if target is None else st[target]["score"],
                    target or "",
                )
            )
    if not options:
        require(
            code
            == (
                "full"
                if len(st) == 5 and all(z["filled"] for z in st.values())
                else "overlap"
            )
        )
        return None
    _, score, old = min(options)
    if old and p.score <= score:
        require(code == "priority")
        return None
    require(old == v["old"])
    kept = [r for s, r in st.items() if s != old]
    links = sum(z["link"] for z in kept)
    ratio = (
        1 / (links + 1)
        if arm == "ladder"
        else (0.5 if arm == "half" and links else 1.0)
    )
    close(float(v["scale"]), ratio)
    require(links == int(v["group"]))
    base = float(v["base"])
    nominal = sum(z["nominal"] for z in kept)
    reserved = sum(z["risk"] for z in kept)
    cap = reserved if ratio == 1 else max(reserved, base * (0.0125 - 0.0025 * ratio))
    result = size(p, info, base, nominal, cap)
    require(code == ("budget" if result is None else "pending"))
    if result is None:
        return None
    return old, result, nominal, reserved


def records(folder, name, pool):
    groups = defaultdict(list)
    with (folder / (name + ".csv")).open(encoding="utf-8-sig", newline="") as file:
        for r in csv.DictReader(file):
            if r["pool"] == pool:
                groups[r["window"], r["mode"], r["arm"]].append(r)
    return groups


def peer_selection(ideas, universe, oracle):
    anchors = defaultdict(list)
    for p in universe:
        if p.m == "stock" and p.source == "break":
            anchors[p.t].append(p)
    pick = {arm: {} for arm in post.ARMS}
    for p in sorted(ideas, key=lambda p: (p.t, -p.score, p.s, p.origin)):
        accept = set()
        if p.m == "crypto" and p.source == "parent":
            accept.update(pick)
        if p.m == "stock" and p.source != "parent":
            batch = anchors[p.origin]
            if not any(q.s == p.s and q.side == p.side for q in batch):
                require(p.source == "retest")
                continue
            siblings = [q for q in batch if q.s != p.s]
            together = False
            for q in siblings:
                x = oracle.hour(p.s, p.origin)
                y = oracle.hour(q.s, p.origin)
                k = sorted(x.keys() & y.keys())
                if len(k) < 48:
                    continue
                try:
                    corr = statistics.correlation([x[i] for i in k], [y[i] for i in k])
                except statistics.StatisticsError:
                    continue
                together |= corr * p.side * q.side >= 0.7
            if bool(siblings) == (p.t == p.origin):
                accept.add("tandem")
            if together == (p.t == p.origin):
                accept.update(("aligned", "aligned_pair"))
            else:
                accept.add("reverse")
        for arm in accept:
            pick[arm].setdefault((p.s, p.drive), p)
    return {a: list(g.values()) for a, g in pick.items()}


def worker(task):
    parent, minute, folder, pool, later = task
    full = []
    arms = post.ARMS if later else ARMS
    acc, requests, orders, trades = [
        records(folder, n, pool) for n in ("accounts", "decisions", "orders", "trades")
    ]
    rows = []
    for w, raw, d, specs, ideas, lo, hi, modes in panels(parent, minute, pool):
        oracle = Oracle(raw)
        if w == "full":
            full = ideas
        selected = (
            peer_selection(ideas, full if w in (*PERIODS, "common") else ideas, oracle)
            if later
            else split(ideas)
        )
        for mode, kw in modes.items():
            delay = kw.get("delay", 0)
            for arm in arms:
                k = w, mode, arm
                (book,) = acc.pop(k)
                seq = requests.pop(k, [])
                log = orders.pop(k, [])
                done = trades.pop(k, [])
                ps = selected[arm if later else source(arm)]
                lookup = {(p.s, p.t): p for p in ps}
                counts = Counter((p.t, p.m) for p in ps)
                allowed = []
                for p in ps:
                    if p.t + delay >= hi:
                        continue
                    if delay:
                        a = d[p.s][0]
                        i = a[:, 0].searchsorted(p.t)
                        if i == len(a) or a[i, 0] != p.t:
                            continue
                        z = a[i]
                        if z[5] > 0 and (
                            z[2] >= p.entry or z[3] <= p.stop
                            if p.side > 0
                            else z[3] <= p.entry or z[2] >= p.stop
                        ):
                            continue
                    allowed.append((p.s, p.t))
                require(allowed == [(r["s"], int(r["t"])) for r in seq])
                pending = {}
                fills = {(r["s"], int(r["t"])): r for r in done}
                offers = defaultdict(list)
                before = defaultdict(list)
                incoming = defaultdict(list)
                after = defaultdict(list)
                for r in seq:
                    offers[int(r["at"])].append(r)
                for ev in log:
                    g = (
                        incoming
                        if ev["action"] in ("replace", "pending")
                        else after
                        if ev["action"] == "fill"
                        else before
                    )
                    g[int(ev["t"])].append(ev)
                peak = linked = 0.0
                tested = marked = scaled = 0
                for t in sorted(
                    offers.keys() | before.keys() | after.keys() | incoming.keys()
                ):
                    for ev in before[t]:
                        prior = pending.pop(ev["s"])
                        require(
                            prior[0] == int(ev["decision"])
                            and prior[1] == (ev["action"] == "exit")
                        )
                    steps = iter(incoming[t])
                    for v in offers[t]:
                        p = lookup[v["s"], int(v["t"])]
                        require(t == p.t + delay)
                        st = json.loads(v["snapshot"])
                        require(st.keys() == pending.keys())
                        for s, q in st.items():
                            stamp, filled, risk, notional = pending[s]
                            require(q["t"] == stamp and q["filled"] == filled)
                            prev = lookup[s, stamp]
                            close(q["score"], prev.score)
                            close(q["risk"], risk)
                            close(q["nominal"], notional)
                            oracle.validate(p, prev, q)
                            tested += 1
                            if filled:
                                audit_mark(t, fills[s, stamp], q, d[s], kw)
                                marked += 1
                            else:
                                require(
                                    not q["locked"]
                                    and not q["red"]
                                    and not q["be"]
                                    and not q["due"]
                                )
                        seed = counts[p.t, p.m] > 1
                        require(int(v["seed"]) == int(seed))
                        result = audit_choice(
                            post.route(arm) if later else arm,
                            v,
                            p,
                            st,
                            seed,
                            specs[p.s],
                        )
                        if result is None:
                            continue
                        old, (_, _, risk, amt), prior, reserved = result
                        if old:
                            ev = next(steps)
                            require(
                                ev["action"] == "replace"
                                and ev["s"] == old
                                and not pending.pop(old)[1]
                            )
                        ev = next(steps)
                        require(
                            ev["s"] == p.s
                            and int(ev["decision"]) == p.t
                            and ev["action"] == "pending"
                        )
                        close(float(ev["risk"]), risk)
                        close(float(ev["nominal"]), prior + amt)
                        close(float(ev["reserve"]), reserved + risk)
                        require(
                            risk <= 0.0025 * float(v["scale"]) * float(v["base"]) + 1e-8
                        )
                        scaled += float(v["scale"]) < 1
                        pending[p.s] = [p.t, False, risk, amt]
                        peak = max(peak, reserved + risk)
                        linked = max(
                            linked,
                            risk
                            + sum(
                                x["risk"]
                                for name, x in st.items()
                                if name != old and x["link"]
                            ),
                        )
                    require(next(steps, None) is None)
                    for ev in after[t]:
                        row = pending[ev["s"]]
                        require(not row[1] and row[0] == int(ev["decision"]))
                        row[1] = True
                        close(row[2], float(fills[ev["s"], row[0]]["risk"]))
                require(not pending and scaled == int(book["scaled"]))
                close(peak, float(book["peak_reserve"]))
                close(linked, float(book["peak_group"]))
                rows.append(
                    {
                        "pool": pool,
                        "window": w,
                        "mode": mode,
                        "arm": arm,
                        "applications": len(seq),
                        "fills": len(done),
                        "orders": len(log),
                        "links": tested,
                        "marked": marked,
                        "scaled": scaled,
                    }
                )
    require(not acc and not orders and not requests and not trades)
    print(pool, len(rows), flush=True)
    return rows


def main(parent, minute, folder, dest, later=False):
    dest.mkdir()
    with ProcessPoolExecutor(4) as jobs:
        rows = [
            r
            for part in jobs.map(
                worker, [(parent, minute, folder, p, later) for p in (*POOLS, "paired")]
            )
            for r in part
        ]
    require(len(rows) == 124 * len(post.ARMS if later else ARMS))
    export(dest / "review.csv", rows)
    print(
        {
            k: sum(r[k] for r in rows)
            for k in ("applications", "fills", "orders", "links", "marked", "scaled")
        }
    )


if __name__ == "__main__":
    require(len(sys.argv) == 5 or (len(sys.argv) == 6 and sys.argv[5] == "extra"))
    main(*map(Path, sys.argv[1:5]), later=len(sys.argv) == 6)
