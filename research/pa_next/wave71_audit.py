"""Independent cash-flow and order reconstructions plus same-fill attribution."""

import sys
from collections import defaultdict
from decimal import Decimal
from math import isclose
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from trend70_data import CUT, LAST, RECENT, START, load
from trend70_run import PERIODS
from verify_minute import require
from wave71_book import run
from wave71_history import WINDOWS, archive, verify
from wave71_rank import DAY, FOUR, daily, proposals, screen
from wave71_run import stats
from wave71_trade import Rule, Trade


def close(a, b):
    require(isclose(a, b, rel_tol=1e-8, abs_tol=1e-8))


def ledger(z, info, data, mode):
    d = int(z["side"])
    q = Decimal(z["lots"]) / 2
    require(q >= Decimal(info["minSz"]) and q % Decimal(info["lotSz"]) == 0)
    u = float(q) * 2 * float(info["ctVal"])
    close(u, float(z["u"]))
    decision, start, end, part = map(int, [z[k] for k in ("t", "start", "end", "part")])
    require(
        decision <= start < decision + 2 * FOUR
        and start < end
        and (not part or start < part <= end)
    )
    require(d * (float(z["floor"]) - float(z["stop"])) >= 0)
    e = float(z["fill"])
    x = float(z["exit"])
    if part:
        x = 0.5 * (x + float(z["partial"]))
    fee = (19 if "stress" in mode else 14) / 10000
    gross = d * (x - e) * u
    cost = (x + e) * fee * u
    a, f = data
    funding = 0.0
    for t, rate in f[
        f[:, 0].searchsorted(start, side="right") : f[:, 0].searchsorted(end)
    ]:
        j = a[:, 0].searchsorted(t) - 1
        while a[j, 5] <= 0:
            j -= 1
        require(a[j, 0] >= start)
        funding += d * rate * a[j, 4] * u * (0.5 if part and part <= t else 1.0)
    for k, amount in [
        ("gross", gross),
        ("fees", cost),
        ("funding", funding),
        ("net", gross - cost - funding),
    ]:
        close(float(z[k]), amount)


def orders(log, expected):
    active = {}
    pending = None
    fills = 0
    for z in log:
        s = z["s"]
        event = z["action"]
        ts = int(z["t"])
        score = float(z["score"])
        if pending is not None:
            require(event == "pending" and ts == pending[0] and score > pending[1])
            pending = None
        if event == "pending":
            require(s not in active)
            base = float(z["base"])
            for k, fraction in [
                ("nominal", 0.90),
                ("risk", 0.0025),
                ("reserve", 0.0125),
            ]:
                require(0 < float(z[k]) <= base * fraction + 1e-8)
            active[s] = (False, z["decision"])
        elif event == "fill":
            require(active[s] == (False, z["decision"]))
            active[s] = (True, z["decision"])
            fills += 1
        else:
            require(active.pop(s) == (event == "exit", z["decision"]))
            if event == "replace":
                pending = (ts, score)
        require(len(active) == int(z["slots"]) <= 5)
    require(not active and pending is None and fills == expected)


def reconcile(src, keys, specs, data, history):
    tallies = defaultdict(float)
    counts = defaultdict(int)
    logs = defaultdict(list)

    def key(z):
        return tuple(z[k] for k in keys)

    for z in loadcsv(src / "orders.csv"):
        logs[key(z)].append(z)
    win = None
    for z in loadcsv(src / "trades.csv"):
        current = z.get("window", "")
        mode = key(z)[-1]
        if current != win:
            win = current
            universe = (
                archive(history, current, specs)[0] if current in WINDOWS else data
            )
        if "minute" in mode and universe is data:
            with np.load(history / "minutes.npz") as f:
                universe = {s: (f[s], data[s][1]) for s in f.files}
        s = z["s"]
        ledger(z, specs[s], universe[s], mode)
        tallies[key(z)] += float(z["net"])
        counts[key(z)] += 1
    for z in loadcsv(src / "summary.csv"):
        close(tallies[key(z)], float(z["net"]))
        require(counts[key(z)] == int(z["fills"]))
        if key(z) in logs:
            orders(logs[key(z)], counts[key(z)])
    return sum(counts.values()), sum(len(x) for x in logs.values())


def matched(p, z, data, info, rule):
    h = Trade(
        p,
        rule,
        float(info["tickSz"]),
        tuple(float(z[k]) for k in ("lots", "u", "risk", "nominal")),
    )
    a, f = data
    rates = dict(f)
    i = a[:, 0].searchsorted(p.t)
    for t in range(p.t, LAST, 900):
        real = i < len(a) and a[i, 0] == t
        h.step(t, a[i] if real else None, rates.get(t, 0), t + 900 == LAST)
        i += int(real)
        if h.tag:
            break
    require(h.start == int(z["start"]) and h.e == float(z["fill"]))
    return h.ledger()


def compare(valid, dest, plans, data, specs, ranks):
    known = {(p.t, p.s): p for p in plans if p.kind == "B"}
    rows = []
    for z in loadcsv(valid / "trades.csv"):
        if z["window"] != "full" or z["mode"] != "base":
            continue
        s = z["s"]
        p = known[int(z["t"]), s]
        row = {
            "s": s,
            "m": z["m"],
            "t": p.t,
            "trim": z["trim"] or "none",
            "tp": int(z["tp"]),
            "be": int(z["be"]),
        }
        for k, r in [
            ("base", Rule(timeout=DAY)),
            ("late", Rule(timeout=DAY, early=False)),
            ("fixed", Rule(timeout=DAY, fixed=True)),
            ("week", Rule()),
        ]:
            result = matched(p, z, data[s], specs[s], r)
            row[k] = result["net"]
            row[k + "_back"] = result["back"]
        close(row["base"], float(z["net"]))
        rows.append(row)
    export(dest / "paired.csv", rows)
    eligible = daily(data, specs, ranks)
    other = [
        p
        for s, (a, _) in data.items()
        for p in proposals(s, specs[s], a, eligible, peers=True)
        if p.kind == "other"
    ]
    rates = {s: dict(f) for s, (_, f) in data.items()}
    result = []
    for period, (lo, hi) in PERIODS.items():
        book = run(other, data, specs, rates, Rule(timeout=DAY), lo, hi)
        result.append(dict(period=period, **stats(book)[0]))
    export(dest / "peers.csv", result)


def main(folder, history, study, valid, dest):
    verify(history)
    data, specs, ranks = load(folder)
    print(
        "first",
        reconcile(study, ["kind", "period", "case"], specs, data, history),
        flush=True,
    )
    print(
        "second", reconcile(valid, ["window", "mode"], specs, data, history), flush=True
    )
    plans = screen(data, specs, ranks)
    for t in (START + 42 * DAY + FOUR, CUT, RECENT + 3 * FOUR):
        prefix = {
            s: (a[: a[:, 0].searchsorted(t)], f[f[:, 0] < t])
            for s, (a, f) in data.items()
            if a[0, 0] < t
        }
        sample = screen(prefix, specs, {k: v for k, v in ranks.items() if k[1] <= t})
        require(sample == [p for p in plans if p.t <= t])
        print("truncated", t, len(sample), flush=True)
    dest.mkdir()
    compare(valid, dest, plans, data, specs, ranks)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
