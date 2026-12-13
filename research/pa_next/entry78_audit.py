"""Independent signal rebuild and monetary reconciliation plus matched-count controls."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from compare import export, loadcsv
from entry78_run import panels
from entry78_signal import ARMS, check
from floor72_audit import align
from follow73_audit import test_phase
from retain76_audit import observe
from trend70_data import RECENT, START, date
from value75_audit import independent
from value75_panel import POOLS
from verify_minute import require
from wave71_audit import close, ledger, orders
from wave71_rank import DAY


def key(r):
    return tuple(r[k] for k in ("pool", "entry_rule", "window", "mode", "arm"))


def group(rows):
    result = defaultdict(list)
    for r in rows:
        result[key(r)].append(r)
    return result


def match(root, study, roll):
    def select(path):
        with path.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["arm"] == "guard":
                    yield r

    for folder, old, file in (
        (study, "accounts", "accounts"),
        (study, "accounts", "trades"),
        (roll, "rolling", "rolling"),
    ):
        for r, s in zip(
            select(root / old / (file + ".csv")),
            select(folder / (file + ".csv")),
            strict=True,
        ):
            # PA77-only watch diagnostics are excluded, not trade economics.
            missing = set(r) - set(s)
            require(
                missing
                <= {
                    "watch",
                    "state",
                    "watch_net",
                    "watch_peak",
                    "watch_carry",
                    "watch_fees",
                    "entry_room",
                    "line_room",
                    "touched",
                    "next_at",
                    "next_net",
                    "next_room",
                    "next_touch",
                    "followed",
                    "watches",
                    "confirms",
                    "observed_loss",
                    "available_loss",
                    "cross",
                    "weak_at",
                    "raised_at",
                    "bank",
                    "below",
                    "request",
                    "harvest_loss",
                    "requested_loss",
                    "peak_to_loss",
                }
            )
            align([{k: v for k, v in r.items() if k not in missing}], [s])


def bootstrap(roll, months, variants=ARMS, entry="drive"):
    rng = np.random.default_rng(78)
    ii = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, -1
    )[:, :22]
    expect = [date(s) for s in range(START, RECENT + 1, DAY)]
    for sample in POOLS:
        for mode in ("base", "stress"):
            for arm in variants:
                z = [
                    r
                    for r in roll
                    if (r["pool"], r["mode"], r["arm"]) == (sample, mode, arm)
                ]
                require(
                    [r["start"] for r in z] == expect
                    and len(z) == 589
                    and max(int(r["slots"]) for r in z) <= 5
                )
                require(all(int(r["extended"]) == int(r["eligible"]) for r in z))
                x = np.array([float(r["pct"]) for r in z])
                series = months[sample, entry, "full", mode, arm]
                require(
                    len(series) == 23
                    and series[0]["month"] == "2025-02"
                    and series[-1]["month"] == "2026-12"
                )
                m = np.array([float(r["net"]) for r in series[:-1]])
                money = m[ii].sum(axis=1)
                if arm == "guard":
                    base = money
                low, high = np.percentile(money, [2.5, 97.5])
                dl, dh = np.percentile(money - base, [2.5, 97.5])
                yield {
                    "pool": sample,
                    "mode": mode,
                    "arm": arm,
                    "positive": int(sum(x > 0)),
                    "median": np.median(x),
                    "minimum": min(x),
                    "start": z[x.argmin()]["start"],
                    "last": z[x.argmin()]["last"],
                    "max_dd": max(float(r["dd"]) for r in z),
                    "over": max(int(r["over"]) for r in z),
                    "months": int(sum(m > 0)),
                    "med_month": np.median(m),
                    "low_month": min(m),
                    "top_month": max(m),
                    "total": sum(m),
                    "low": low,
                    "high": high,
                    "delta_low": dl,
                    "delta_high": dh,
                }


def independent_times(p, a):
    # Rebuild from arrays and indices, without Sequence or prepare.
    o = p.t
    d = p.side
    i, j, k = a[:, 0].searchsorted([o - 14400, o, o + 28800 - 900])
    require(j - i == 16 and p.origin == o)
    rows = a[i:k]
    top, bottom = (2, 3) if d == 1 else (3, 2)
    l = d * p.level
    ends = {"guard": o, "cancel": o}
    pivot = {}
    last_gap = -1
    beyond = None
    back = False
    pending = None
    recoveries = []
    for m, b in enumerate(rows):
        t = int(b[0])
        end = t + 900
        if m >= 16 and (
            t != o + (m - 16) * 900
            or b[5] <= 0
            or d * (b[top] - p.entry) >= 0
            or d * (b[bottom] - p.stop) <= 0
        ):
            break
        if b[5] <= 0:
            last_gap = m
            beyond = pending = None
            recoveries.clear()
            continue
        if beyond is None:
            if d * b[4] > l:
                beyond = m
        else:
            if d * b[4] <= l:
                back = True
            if pending is None:
                if d * b[bottom] <= l or d * (b[bottom] - rows[m - 1, bottom]) < 0:
                    pending = m
            elif (
                d * b[4] > max(l, d * rows[m - 1, top], d * b[1])
                and d * (b[4] - (b[2] + b[3]) * 0.5) >= 0
            ):
                recoveries.append(
                    (int(rows[pending, 0]), min(d * rows[pending : m + 1, bottom]) <= l)
                )
                pending = None
        if end < o:
            continue
        if end == o and last_gap == -1 and not back and beyond is not None:
            ends["mix"] = o
        if pending is not None or not recoveries:
            continue
        for name, ok in (
            ("first", True),
            ("mix", True),
            ("test", recoveries[-1][1]),
            ("second", len(recoveries) >= 2),
        ):
            if ok and name not in ends:
                ends[name] = end
                pivot[name] = recoveries[-1][0]
    return ends, pivot


def candidates(records, original, arm, delay, hi):
    result = {}
    for p, times, anchors in records:
        if arm not in times:
            continue
        t = times[arm]
        if not t + delay < min(hi, p.origin + 28800):
            continue
        if delay and arm in ("mix", "cancel"):
            a = original[p.s][0]
            j = a[:, 0].searchsorted(t)
            if (
                j < len(a)
                and a[j, 0] == t
                and a[j, 5] > 0
                and p.side * (a[j, 4] - p.level) < 0
            ):
                continue
        idx = p.s, t
        if idx not in result or (-p.score, p.origin) < (
            -result[idx][0].score,
            result[idx][0].origin,
        ):
            result[idx] = p, anchors.get(arm, 0)
    return result


def crossed(a, p, t, end):
    left, right = a[:, 0].searchsorted([t, end], side="left")
    block = a[left:right]
    return any(
        b[0] + 900 <= end and b[5] > 0 and p.side * (b[4] - p.level) < 0 for b in block
    )


def verify_orders(log, scheduled, delay, data, arm, width):
    for e in log:
        p, _ = scheduled[e["s"], int(e["decision"])]
        t = int(e["t"])
        post = int(e["decision"]) + delay
        close(float(e["score"]), p.score)
        require(t >= post)
        if e["action"] == "pending":
            require(t == post)
        if e["action"] == "withdraw":
            require(arm in ("cancel", "mix") and t % 900 == 0)
            a = data[p.s][0]
            j = a[:, 0].searchsorted(t - 900)
            require(
                a[j, 0] == t - 900
                and a[j, 5] > 0
                and p.side * (a[j, 4] - p.level) < 0
                and not crossed(a, p, post, t - 900)
            )
        if e["action"] == "expiry":
            require(t == p.origin + 28800)


def placebo(rows, rng):
    money = np.zeros(10000)
    fixed = used = variable = 0
    for bucket in rows.values():
        n = len(bucket)
        count = sum(keep for _, keep in bucket)
        used += count
        fixed += sum(v for v, keep in bucket if keep)
        if not count:
            continue
        values = np.asarray([v for v, _ in bucket])
        if n == count:
            money += sum(values)
        else:
            variable += n
            draw = rng.random((len(money), n))
            choose = np.argpartition(draw, count - 1, axis=1)[:, :count]
            money += values[choose].sum(axis=1)
    low, high = np.percentile(money, [2.5, 97.5])
    return {
        "used": used,
        "exchangeable": variable,
        "actual": fixed,
        "mean": money.mean(),
        "low": low,
        "high": high,
        "diff": fixed - money.mean(),
        "upper": (1 + np.sum(money >= fixed - 1e-8)) / 10001,
    }


def verify_pairs(k, before, after, rows, y, scheduled, original, delay):
    old = {(r["s"], int(r["origin"]), int(r["side"])): r for r in before}
    new = {(r["s"], int(r["origin"]), int(r["side"])): r for r in after}
    require(
        len(old) == len(before)
        and len(new) == len(after)
        and len(rows) == len(old.keys() | new.keys())
    )
    allowed = {(p.s, p.origin, p.side): t for (s, t), (p, _) in scheduled.items()}
    avoid = forgo = 0.0
    strata = defaultdict(list)
    for row in rows:
        identity = row["s"], int(row["origin"]), int(row["side"])
        u = old.get(identity)
        v = new.get(identity)
        require(u or v)
        close(float(row["old"]), float(u["net"]) if u else 0.0)
        close(float(row["new"]), float(v["net"]) if v else 0.0)
        if not u:
            continue
        t = allowed.get(identity)
        keep = t is not None and t + delay <= int(u["start"])
        if keep and k[-1] in ("cancel", "mix"):
            a = original[u["s"]][0]
            j = a[:, 0].searchsorted(t)
            l = a[:, 0].searchsorted(int(u["start"]) // 900 * 900)
            for b in a[j:l]:
                if b[5] > 0 and int(u["side"]) * (b[4] - float(u["level"])) < 0:
                    keep = False
        require(keep == bool(int(row["retained"])))
        if v:
            require(
                keep
                and u["start"] == v["start"]
                and float(u["fill"]) == float(v["fill"])
            )
        val = float(u["net"])
        strata[date(identity[1])[:7], u["m"], identity[2]].append((val, keep))
        if not keep:
            avoid += max(0.0, -val)
            forgo += max(0.0, val)
    close(avoid, float(y["avoided"]))
    close(forgo, float(y["forgone"]))
    close(avoid - forgo, float(y["fixed_gain"]))
    gain = sum(float(z["net"]) for z in after) - sum(float(z["net"]) for z in before)
    close(float(y["gain"]), gain)
    close(float(y["reallocation"]), gain - avoid + forgo)
    require(
        int(y["new_loss"])
        == sum(float(new[a]["net"]) < -1e-8 for a in new.keys() - old.keys())
    )
    require(
        int(y["worse"])
        == sum(
            float(new[a]["net"]) < min(0, float(old[a]["net"])) - 1e-8
            for a in new.keys() & old.keys()
        )
    )
    return strata


def main(root, study, roll, out):
    check()
    match(root, study, roll)
    raw = loadcsv(study / "accounts.csv")
    accounts = {key(r): r for r in raw}
    trades, events, month, days, pairs = [
        group(loadcsv(study / (name + ".csv")))
        for name in ("trades", "orders", "months", "days", "pairs")
    ]
    impact = {key(r): r for r in loadcsv(study / "impact.csv")}
    signals = {
        (r["pool"], r["window"], r["s"], int(r["origin"])): r
        for r in loadcsv(study / "signals.csv")
    }
    rolling = loadcsv(roll / "rolling.csv")
    require(len(raw) == len(accounts) == 1104 and len(rolling) == 21204)
    rng = np.random.default_rng(78)
    checked = n = 0
    gates = []
    diagnostics = []
    base = root / "parent/parent"
    for pool in POOLS:
        for w, ps, original, data, specs, lo, hi, modes in panels(
            base / "baseline", base / "outside", pool
        ):
            print(pool, w, flush=True)
            records = []
            for p in ps:
                if not lo <= p.origin < hi:
                    continue
                a = original[p.s][0]
                times, anchors = independent_times(p, a)
                records.append((p, times, anchors))
                sig = signals[pool, w, p.s, p.origin]
                require(all(times.get(k, 0) == int(sig[k]) for k in ARMS))
                if "minute" not in modes:
                    if w not in ("early", "later", "recent", "common"):
                        independent(p, a, float(specs[p.s]["tickSz"]))
                    checked += 1
            for entry in ("drive", "ref"):
                chosen = [x for x in records if entry == "ref" or x[0].pushes >= 2]
                for mode, kw in modes.items():
                    delay = kw.get("delay", 0)
                    for arm in ARMS:
                        k = pool, entry, w, mode, arm
                        acct = accounts[k]
                        z = trades[k]
                        scheduled = candidates(chosen, original, arm, delay, hi)
                        require(
                            len(scheduled) == int(acct["candidates"])
                            and len(z) == int(acct["fills"])
                        )
                        orders(events[k], len(z))
                        verify_orders(
                            events[k],
                            scheduled,
                            delay,
                            original,
                            arm,
                            kw.get("bar", 900),
                        )
                        close(float(acct["net"]), sum(float(r["net"]) for r in z))
                        close(
                            float(acct["net"]), sum(float(r["net"]) for r in month[k])
                        )
                        close(
                            float(acct["ex3"]),
                            float(acct["net"])
                            - sum(
                                sorted(
                                    [max(0.0, float(r["net"])) for r in z], reverse=True
                                )[:3]
                            ),
                        )
                        if days[k]:
                            close(
                                float(acct["net"]), float(days[k][-1]["equity"]) - 500
                            )
                        for r in z:
                            p, anchor = scheduled[r["s"], int(r["t"])]
                            require(
                                p.origin == int(r["origin"])
                                and anchor == int(r["anchor"])
                                and int(r["t"]) + delay
                                <= int(r["start"])
                                < p.origin + 28800
                            )
                            close(p.entry, float(r["entry"]))
                            close(p.stop, float(r["stop"]))
                            ledger(r, specs[p.s], data[p.s], mode)
                            test_phase(dict(r, arm="extend"), data[p.s], mode)
                            observe(r, data[p.s], mode)
                            n += 1
                        if arm == "guard":
                            original_book = acct
                            before = z
                            continue
                        y = impact[k]
                        strata = verify_pairs(
                            k, before, z, pairs[k], y, scheduled, original, delay
                        )
                        if w in ("full", "recent") and mode in ("base", "stress"):
                            row = {
                                "pool": pool,
                                "entry_rule": entry,
                                "window": w,
                                "mode": mode,
                                "arm": arm,
                            }
                            comparison = placebo(strata, rng)
                            close(
                                comparison["actual"],
                                float(original_book["net"]) + float(y["fixed_gain"]),
                            )
                            diagnostics.append(dict(row, **comparison))
                            tests = {
                                "positive": float(acct["net"]) > 0,
                                "profit": float(y["gain"]) >= -1e-8,
                                "dd": float(acct["dd"])
                                <= float(original_book["dd"]) + 1.0e-8,
                                "back": float(acct["back"])
                                <= float(original_book["back"]) + 1.0e-8,
                                "worse": int(y["worse"]) == 0,
                                "extra": int(y["new_loss"]) == 0,
                                "protected": int(acct["tp_loss"]) == 0,
                                "budget": int(acct["over"]) == 0,
                            }
                            gates.append(dict(row, **tests, passed=all(tests.values())))
    require(
        checked == len(signals)
        and n == sum(map(len, trades.values()))
        and len(gates) == 120
    )
    out.mkdir()
    export(out / "summary.csv", list(bootstrap(rolling, month)))
    export(out / "acceptance.csv", gates)
    export(out / "placebo.csv", diagnostics)
    counts = {
        "signals": checked,
        "accounts": len(accounts),
        "fills": n,
        "events": sum(map(len, events.values())),
        "pairs": sum(map(len, pairs.values())),
        "rolling": len(rolling),
        "gates": len(gates),
    }
    export(out / "audit.csv", [counts])
    print(counts)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
