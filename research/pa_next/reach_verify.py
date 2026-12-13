"""Independent replay audit and decomposition of the economic effect of each queue."""

import json
from collections import Counter
from decimal import Decimal
from functools import lru_cache
from math import fsum
from pathlib import Path

from balance_study import StudyTape
from chain_queue import audit
from chain_study import load
from compare import export, loadcsv
from entry_audit import queue, sample
from follow_verify import conversion
from impulse_verify import window
from reach import ACCOUNT, FINAL, QUEUE
from reach_run import SAMPLES
from verify_minute import require, same
from window_order import Pending


def exact(p, z, row):
    # Compute on reflected prices from the raw tape, without calling measure().
    require(
        z.shape == (15, 6)
        and all(r[0] == p.end - 60 * (15 - j) for j, r in enumerate(z))
    )
    tick = lambda x: Decimal(str(x)) * p.side
    o = tick(z[0, 1])
    hi = max(tick(r[2 if p.side == 1 else 3]) for r in z)
    lo = min(tick(r[3 if p.side == 1 else 2]) for r in z)
    c = tick(z[-1, 4])
    t = tick(p.entry)
    liquid = all(r[5] > 0 for r in z)
    flags = dict(
        near=liquid and c + hi - lo >= t,
        body=liquid and 2 * c >= t + o,
        press=liquid and 2 * c >= max(t + o, hi + lo),
        target=liquid and 2 * c >= max(tick(p.partial) + o, hi + lo),
    )
    require(
        t > c
        and int(row["end"]) == p.end
        and row["symbol"] == p.symbol
        and int(row["side"]) == p.side
    )
    require(
        int(row["liquid"]) == liquid and int(row["favorable"]) == (2 * c >= hi + lo)
    )
    require(
        (t - c, hi - lo, c - o, tick(p.partial) - c)
        == tuple(Decimal(row[x]) for x in ["gap", "span", "move", "remaining"])
    )
    for name, (_, gate) in ACCOUNT.items():
        if not gate or flags[gate]:
            same(row[name], p.entry)
        else:
            require(row[name] == "")
    return flags


def effect(pairs, fills, attempts):
    result = []
    for x in pairs:
        seed = x["seed"]
        before, after = (
            {
                r["key"]: float(r["net"])
                for r in fills
                if r["seed"] == seed and r["mode"] == mode
            }
            for mode in ("fifo", "swap")
        )
        taken = {
            r["new"]
            for r in attempts
            if r["seed"] == seed and r["outcome"] == "confirmed"
        }
        removed = {
            r["old"]
            for r in attempts
            if r["seed"] == seed and r["outcome"] != "uncertain"
        }
        both = before.keys() & after.keys()
        lost = before.keys() - both
        new = after.keys() - both
        directly = new & taken
        foregone = fsum(max(0, before[k]) for k in lost)
        shield = -fsum(min(0, before[k]) for k in lost)
        size = fsum(after[k] - before[k] for k in both)
        replacement = fsum(after[k] for k in directly)
        displaced = -fsum(before[k] for k in lost & removed)
        other = fsum(after[k] for k in new - taken) - fsum(
            before[k] for k in lost - removed
        )
        net = fsum((replacement, displaced, other, size))
        same(net, x["delta"])
        same(size, x["weight"])
        same(shield, x["avoided"])
        same(foregone, shield + size + float(x["extra"]) - net)
        result.append(
            dict(
                seed=seed,
                net=net,
                replacement=replacement,
                displaced=displaced,
                indirect=other,
                resize=size,
                missed_profit=foregone,
                avoided_loss=shield,
                admitted=len(directly),
                old_removed=len(lost & removed),
            )
        )
    return result


def benchmark(new, ref):
    groups = Counter()
    for r, b in zip(new, ref, strict=True):
        require(r["seed"] == b["seed"])
        for k in ("net", "dd", "debit", "back"):
            d = float(r["swap_" + k]) - float(b["swap_" + k])
            if k in ("dd", "back"):
                d = -d
            groups[k + "_worse"] += int(d < -1e-8)
            groups[k + "_better"] += int(d > 1e-8)
    return groups


def verify(root, dest, n, out):
    _, bank, q = SAMPLES[n]
    src, rep, aq = dest / (n + "View"), dest / n, dest / q
    depth = root / "depth.json" if n == "late" else None
    v = sample(
        rep,
        aq,
        root / n,
        depth,
        timing=True,
        follow=True,
        reach=True,
        bridge=n == "middle",
    )
    periods, _, _, pools = load(src, root / "parent" / bank)
    plans = {p.key: p for p in pools["focus"][0]}
    folder = dest / (n + "Path")
    for f in (root / (n + "Path")).iterdir():
        require(f.read_bytes() == (folder / f.name).read_bytes())
    events = json.loads((folder / "events.json").read_text())
    state = json.loads((folder / "pending.json").read_text())
    raw = {k: Pending(**x) for k, x in state["focus"].items()}
    from follow import lock_clock

    locked = lock_clock(raw)
    data = loadcsv(rep / "evidence.csv")
    grades = {r["key"]: r for r in data}
    require(len(data) == len(plans) and grades.keys() == plans.keys())
    facts = {}
    marks = []
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for k, p in plans.items():
            a, _ = tape.prices(periods[k], p.symbol)
            j = a[:, 0].searchsorted(p.end)
            facts[k] = exact(p, a[j - 15 : j], grades[k])
        for name, (mode, gate) in ACCOUNT.items():
            tr = loadcsv(rep / (name + "_14_0_trades.csv"))
            for r in tr:
                k = r["key"]
                require(k in events[mode] and (not gate or facts[k][gate]))
                a, f = tape.prices(periods[k], r["symbol"])
                mark = window(r, a, f, float(tape.meta[r["symbol"]]["ctVal"]))
                same(r["net"], mark["net"])
                marks.append(dict(rule=name, **mark))
    export(out / (n + "_marks.csv"), marks)
    v["baseline"] = 0
    for prefix in ("focus", "confirm", "trailC", "trailF"):
        for f in (root / n).glob(prefix + "_*.csv"):
            require(f.read_bytes() == (rep / f.name).read_bytes())
            v["baseline"] += 1
    v["missing"] = sum(int(r["liquid"]) == 0 for r in data)
    v["direct"] = {}
    for label, (path, gate) in ACCOUNT.items():
        ks = [k for k, row in facts.items() if not gate or row[gate]]
        hit = sum(k in events[path] for k in ks)
        v["direct"][label] = dict(
            eligible=len(ks),
            trigger=sum(bool(state[path][k]["hit"]) for k in ks),
            paths=hit,
        )
    parts = []
    batch = dest / (q + "Batch")
    v["queue"].update(queue(batch, data, labels=FINAL))
    for label, (path, gate) in (QUEUE | FINAL).items():
        results = v["queue"][label]
        read = lambda x, s: loadcsv(
            (batch if x in FINAL else aq) / (x + "_" + s + ".csv")
        )
        attempts, pairs, fills = [
            read(label, kind) for kind in ("requests", "paired", "fills")
        ]
        if label in FINAL:
            require(len({(x["seed"], x["start"]) for x in attempts}) == len(attempts))
            require(all(int(x["start"]) == plans[x["old"]].end for x in attempts))
        if label == path:
            for kind in ("requests", "paired", "fills"):
                f = label + "_" + kind + ".csv"
                require((aq / f).read_bytes() == (root / q / f).read_bytes())
                v["baseline"] += 1
        for row in attempts:
            old, new = row["old"], row["new"]
            if gate:
                require(grades[old]["liquid"] == grades[new]["liquid"] == "1")
                require(facts[new][gate] and not facts[old][gate])
            if label == "onlyPress":
                require(facts[old]["press"] and facts[new]["press"])
            rec = {
                k: float(w)
                if k.endswith(("risk", "margin"))
                else int(w)
                if k in ("start", "ack")
                else w
                for k, w in row.items()
            }
            audit(rec, plans, raw if path == "focus" else locked)
        if label == "onlyPress":
            require(all(facts[r["key"]]["press"] for r in fills))
        elif gate or label in FINAL:
            require(
                [x for x in fills if x["mode"] == "fifo"]
                == [x for x in read(path, "fills") if x["mode"] == "fifo"]
            )
        c = conversion(attempts, fills, state[path], events[path])
        b = benchmark(pairs, read(path, "paired"))
        results.update(
            conversion=c,
            matched=b,
            qualified=bool(
                results["screen"]
                and c["filled"] > 0
                and not any(b[k] for k in b if k.endswith("_worse"))
            ),
        )
        ed = effect(pairs, fills, attempts)
        results["impact"] = {
            k: fsum(row[k] for row in ed) / len(ed)
            for k in ("replacement", "displaced", "indirect", "resize", "net")
        }
        same(results["impact"]["net"], results["mean"])
        parts.extend(dict(rule=label, **r) for r in ed)
    export(out / (n + "_effect.csv"), parts)
    return v


def review(root, dest):
    out = dest / "verified"
    out.mkdir()
    results = {n: verify(root, dest, n, out) for n in SAMPLES}
    accepted = {
        k: all(v["gates"][k]["passed"] for v in results.values()) for k in ACCOUNT
    }
    swaps = {
        k: all(v["queue"][k]["qualified"] for v in results.values())
        for k in (QUEUE | FINAL)
    }
    for n, v in results.items():
        print(n, v["checks"], v["baseline"], v["missing"])
    print(accepted, swaps)
    (out / "check.json").write_text(
        json.dumps(
            dict(**results, accepted=accepted, swaps=swaps), allow_nan=False, indent=1
        )
    )


if __name__ == "__main__":
    import sys

    review(*map(Path, sys.argv[1:]))
