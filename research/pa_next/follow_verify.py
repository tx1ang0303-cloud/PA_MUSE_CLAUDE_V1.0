"""Independent confirmation times, protected marks, cash and paired queue reconciliation."""

import json
from collections import Counter
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from functools import lru_cache
from pathlib import Path

import numpy as np

from balance_study import StudyTape
from chain_study import load
from compare import export, loadcsv
from entry_audit import sample
from follow import ARRIVALS, BASE, EXTRA, POLICIES
from impulse_verify import split, window
from verify_minute import require, same
from window_verify import capacity


def dec(v):
    return Decimal(str(v))


def clocks(p, z, mode):
    """Determine earliest legal arm by sets of closed bar indices, independently of Gate."""
    c = capacity(z, p.end)
    m = z[15:]
    d = p.side
    live = [i for i, r in enumerate(m) if r[5] > 0]
    touches = [i for i in live if (m[i, 2] >= p.entry if d > 0 else m[i, 3] <= p.entry)]
    breaks = [i for i in live if (m[i, 3] <= p.stop if d > 0 else m[i, 2] >= p.stop)]
    spent = [
        i for i in live if (m[i, 2] >= p.partial if d > 0 else m[i, 3] <= p.partial)
    ]
    over = {i for i in live if d * (m[i, 4] - p.entry) > 0}
    clean = {
        i for i in over if d * (dec(m[i, 4]) * 2 - dec(m[i, 2]) - dec(m[i, 3])) >= 0
    }
    time = lambda i: p.end + 60 * i if i < 15 else 0
    probe = min(touches, default=15)
    leak = min(breaks, default=15)
    if mode == "focus":
        return (
            time(probe),
            p.end,
            time(probe),
            "trigger" if probe < 15 else "expired",
            c,
        )
    if leak < probe:
        return 0, 0, 0, "broken", c
    if probe == 15:
        return 0, 0, 0, "expired", c
    arm = 0

    def done(reason, t=15):
        return time(probe), arm, time(t), reason, c

    trial = probe
    reject = ""
    if mode in ("confirm", "follow") and probe not in over:
        reject = "weak"
    elif mode == "follow":
        trial = probe + 1
        if trial == 15:
            return done(
                "broken" if leak == probe else "spent" if probe in spent else "expired"
            )
        if trial not in clean or d * (m[trial, 4] - m[probe, 4]) <= 0:
            reject = "stall"
    elif mode == "recover" and probe in over:
        reject = "not_failed"
    elif mode in ("recover", "either"):
        trial = min((j for j in clean if j >= probe), default=15)
    goal = min(spent, default=15)
    if leak < 15 and leak <= min(goal, trial):
        return done("broken")
    if goal < 15 and goal <= trial:
        return done("spent")
    if reject:
        return done(reject)
    if trial == 15:
        return done("expired")
    if trial == 14:
        return done("too_late")
    c = min(c, capacity(z, time(trial + 1)))
    if c < 90:
        return done("capacity")
    arm = time(trial + 1)
    hit = min((i for i in touches if i > trial), default=15)
    if leak < hit:
        return done("broken")
    if hit < 15:
        return done("trigger", hit)
    return done("expired")


def guard(p, event, a, f, tick, kind, *, ignored=()):
    require(event["net_rule"] == kind)
    i, j = event["entry_time"], event["exit_end"]
    rates = {int(t): v for t, v in f if p.end - 28800 <= t < j}
    left = 1.0
    gross = paid = high = 0.0
    d = p.side
    entry = turnover = event["entry"]
    half = event["first"] or event["trim"]
    armed = 0
    for t, o, h, l, c, v in a[a[:, 0].searchsorted(i) : a[:, 0].searchsorted(j - 60)]:
        if t > i and t in rates:
            paid += d * rates[t] * left * o
        if not v:
            continue
        if t == half:
            left = 0.5
            px = event["trim_px"] if event["trim"] else event["half"]
            gross = d * (px - entry) * 0.5
            turnover += px * 0.5
        stamp = int(t) + 60
        reserve = 0
        if stamp % 3600 >= 2700:
            hour = stamp - stamp % 3600
            reserve = max(
                [0.0]
                + [
                    d * r
                    for k, r in rates.items()
                    if hour - 25200 <= k <= hour and not k % 3600
                ]
            )
        net = (
            gross
            + d * left * (c - entry)
            - 0.0019 * (turnover + left * c)
            - max(0.0, paid)
            - left * p.entry * (reserve + 0.0005)
        )
        if kind == "bar" and (stamp % 900 != 0 or stamp in ignored):
            continue
        if armed or net >= 2 * tick * left:
            armed = armed or stamp
            high = max(high, net)
    require(event["net_armed"] == armed)
    require(not event["net_changed"] or armed and armed <= event["net_changed"] < j)
    same(high, event["net_peak"])
    same(high * 0.5 if kind in ("trail", "bar") else 0.0, event["net_floor"])


def conversion(pairs, fills, pending, events):
    # One candidate can itself be removed later in the same batch.
    # Count its actual queue exit before looking at any price-path reason.
    order = lambda r, k: (r["seed"], r[k])
    removed = {}
    results = Counter()
    converted = set()
    before, after = {}, {}
    for r in fills:
        bucket = after if r["mode"] == "swap" else before
        k = order(r, "key")
        require(k not in bucket)
        bucket[k] = float(r["net"])
    for r in pairs:
        k = order(r, "old")
        if r["outcome"] != "uncertain":
            require(k not in removed and k not in after)
            removed[k] = r
    for r in pairs:
        key = r["new"]
        k = order(r, "new")
        if r["outcome"] != "confirmed":
            require(k not in after)
            continue
        if k in removed:
            require(int(removed[k]["start"]) >= int(r["ack"]))
            reason = "superseded"
        elif k in after:
            require(key in events and events[key]["entry_time"] >= int(r["ack"]))
            converted.add(key)
            reason = "filled"
        else:
            require(key not in events)
            reason = pending[key]["reason"]
            if reason == "trigger":
                reason = "collar"
        results[reason] += 1
    require(sum(results.values()) == sum(r["outcome"] == "confirmed" for r in pairs))
    excluded = before.keys() - after.keys()
    extra = after.keys() - before.keys()
    return dict(
        filled=results["filled"],
        unique=len(converted),
        stock=sum("stock" in r["new"] or "stock" in r["old"] for r in pairs),
        reasons=results,
        excluded=Counter(k[1] for k in sorted(excluded)),
        extra=Counter(k[1] for k in sorted(extra)),
        displaced=Counter(
            removed[k]["outcome"] if k in removed else "other" for k in sorted(excluded)
        ),
        changed=sum(before[k] != after[k] for k in before.keys() & after.keys()),
    )


def review(src, bank, folder, account, q, prior, depth, report, bridge):
    v = sample(account, q, prior, depth, timing=True, follow=True, bridge=bridge)
    events = json.loads((folder / "events.json").read_text())
    pending = json.loads((folder / "pending.json").read_text())
    periods, old, base, pools = load(src, bank)
    seq, _, _ = pools["focus"]
    grades = loadcsv(folder / "decisions.csv")
    require(
        (src / "decisions.csv").read_bytes()
        == (account / "evidence.csv").read_bytes()
        == (folder / "decisions.csv").read_bytes()
    )
    counts = {m: Counter() for m in POLICIES}
    require(set(events) == set(pending) == set(POLICIES))
    for mode in POLICIES:
        require(events[mode].keys() <= pending[mode].keys() == {p.key for p in seq})
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for p, r in zip(seq, grades, strict=True):
            k = p.key
            require(
                k == r["key"]
                and r["symbol"] == p.symbol
                and p.end == int(r["end"])
                and p.side == int(r["side"])
            )
            a, f = tape.prices(periods[k], p.symbol)
            i, j = a[:, 0].searchsorted([p.end - 900, p.expiry])
            z = a[i:j]
            require(np.array_equal(z[:, 0], np.arange(p.end - 900, p.expiry, 60)))
            tick = dec(tape.meta[p.symbol]["tickSz"])
            proofs = {m: clocks(p, z, m) for m in BASE}
            for m in POLICIES:
                rule, kind = EXTRA.get(m, (m, None))
                probe, arm, hit, reason, cap = proofs[rule]
                s = pending[m][k]
                require(
                    float(r[m]) == p.entry
                    and (probe, arm, hit, reason)
                    == tuple(
                        [int(r[m + "_" + j]) for j in ("probe", "arm", "hit")]
                        + [r[m + "_reason"]]
                    )
                )
                same(cap, s["cap"])
                same(cap, r[m + "_cap"])
                require(
                    s["reason"] == reason
                    and s["release"] == (hit + 60 if hit else p.expiry)
                    and s["hit"] == hit
                )
                e = events[m].get(k)
                counts[m][reason] += 1
                if not hit:
                    require(e is None)
                    continue
                require(
                    p.end <= arm <= hit < p.expiry and (rule == "focus" or probe < arm)
                )
                step = dec(p.entry * (1 + p.side * 0.0005)) / tick
                collar = tick * step.to_integral_value(
                    rounding=ROUND_FLOOR if p.side > 0 else ROUND_CEILING
                )
                op = dec(z[(hit - p.end) // 60 + 15, 1])
                if p.side * (op - collar) > 0:
                    counts[m]["gap"] += 1
                    require(e is None)
                    continue
                require(
                    e is not None
                    and dec(e["entry"]) == collar
                    and e["entry_time"] == hit
                    and e["initial_stop"] == p.stop
                    and p.side * (e["stop"] - p.stop) >= 0
                    and e["exit_end"] > hit
                    and e["missing"] == 0
                )
                counts[m]["paths"] += 1
                if kind:
                    baseline = events[rule][k]
                    require(
                        e["entry"] == baseline["entry"]
                        and e["entry_time"] == baseline["entry_time"]
                        and e["exit_end"] <= baseline["exit_end"]
                    )
                    guard(p, e, a, f, float(tick), kind)
                    counts[m]["armed"] += int(bool(e["net_armed"]))
                    counts[m]["changed"] += int(bool(e["net_changed"]))
                if m == "focus":
                    require(e == base["staged"][k])
        v["profit"] = {}
        details = []
        for m in POLICIES:
            name = m + "_14_0"
            trades = loadcsv(account / (name + "_trades.csv"))
            peaks = {r["key"]: r for r in loadcsv(account / (name + "_peaks.csv"))}
            rows = []
            for r in trades:
                k = r["key"]
                s = r["symbol"]
                a, f = tape.prices(periods[k], s)
                x = window(r, a, f, float(tape.meta[s]["ctVal"]))
                same(peaks[k]["peak"], x["peak"])
                same(peaks[k]["net"], x["net"])
                e = events[m][k]
                require(
                    int(r["entry_time"]) == e["entry_time"]
                    and int(r["exit_end"]) == e["exit_end"]
                )
                rows.append(x)
                details.append(
                    dict(
                        mode=m,
                        **x,
                        armed=e.get("net_armed", 0),
                        changed=e.get("net_changed", 0),
                    )
                )
            v["profit"][m] = split(rows)
    export(report, details)
    v["paths"] = counts
    v["conversion"] = {}
    for p in ARRIVALS:
        pairs = loadcsv(q / (p + "_requests.csv"))
        fills = loadcsv(q / (p + "_fills.csv"))
        v["conversion"][p] = conversion(pairs, fills, pending[p], events[p])
    return v


def audit(root, tag, depth, out):
    out.mkdir()
    checks = {}
    for name, bank, q in [
        ("past", "early_bank", "fq"),
        ("middle", "bridge_bank", "mq"),
        ("late", "bank", "oq"),
    ]:
        checks[name] = review(
            Path(name + "View" + tag),
            root / bank,
            Path(name + "Path" + tag),
            Path(name + tag),
            Path(q + tag),
            root / name,
            depth if name == "late" else None,
            out / (name + ".csv"),
            name == "middle",
        )
        print(name, checks[name]["checks"], flush=True)
    accepted = {
        p: all(c["gates"][p]["passed"] for c in checks.values()) for p in POLICIES
    }
    swaps = {p: all(c["queue"][p]["screen"] for c in checks.values()) for p in ARRIVALS}
    print(accepted, swaps)
    (out / "check.json").write_text(
        json.dumps(
            dict(**checks, accepted=accepted, swaps=swaps), allow_nan=False, indent=1
        )
    )


if __name__ == "__main__":
    import sys

    root, tag, depth, out = sys.argv[1:]
    audit(Path(root), tag, Path(depth), Path(out))
