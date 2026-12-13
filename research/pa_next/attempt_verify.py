"""Audit PA39 decisions independently from closed 15-minute candles, then verify ledger and quotes."""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from decimal import Decimal as D
from functools import lru_cache
from math import ceil, floor, fsum
from pathlib import Path

import numpy as np

from attempt_inputs import allowed
from attempt_study import MODES, QUEUE, RULES, periods, prepare, reference, select
from balance_study import StudyTape
from chain_cash import postings
from compare import export, loadcsv
from follow_verify import guard
from path_verify import accounts, recheck
from rebound_verify import inspect
from session_queue import joint
from session_setup import signals
from session_study import STOCK, starts
from session_verify import price_test
from verify_minute import require, same


def check_file(name, digest):
    require(
        hashlib.sha256(
            Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        == digest
    )


def check_parent(r, a, tick, actual):
    t = int(r["end"])
    d = int(r["side"])
    cut = int(r["exit_by"] or 0)
    length = 7 if not cut else min(3, (cut - t - 1800) // 900)
    first = a[:, 0].searchsorted(t)
    w = a[first : first + 15 * length]
    require(
        len(w) == length * 15
        and np.array_equal(w[:, 0], t + 60 * np.arange(15 * length))
    )
    z = w.reshape(-1, 15, 6)
    high = z[:, :, 2].max(1) if d == 1 else -z[:, :, 3].min(1)
    low = z[:, :, 3].min(1) if d == 1 else -z[:, :, 2].max(1)
    op = d * z[:, 0, 1]
    cl = d * z[:, -1, 4]
    edge = d * float(r["entry"])
    halt = (
        (low <= d * float(r["stop"]))
        | (high >= d * float(r["partial"]))
        | (z[:, :, 5].min(1) <= 0)
    )
    upto = np.flatnonzero(halt)[0] if halt.any() else length
    tests = (np.r_[True, cl[:-1] < edge]) & (high >= edge)
    count = tests.cumsum()
    expected = {}
    for i in range(upto):
        if count[i] == 0:
            continue
        o, c, h, l = (D(str(float(v[i]))) for v in (op, cl, high, low))
        labels = []
        if tests[i] and c < o and c + tick <= D(str(edge)) and 2 * c <= h + l:
            labels.append("single")
            if count[i] >= 2:
                labels.append("double")
        if (
            i > 0
            and cl[i - 1] >= edge
            and low[i] <= edge <= op[i] < cl[i]
            and 2 * c >= h + l
        ):
            labels.append("hold")
        for mode in labels:
            expected.setdefault(mode, i)
    found = {}
    for row in actual:
        i = row["bar"] - 1
        require(row["end"] == t + (i + 1) * 900 and row["attempts"] == count[i])
        first = int(np.flatnonzero(tests)[0])
        require(row["first_cross"] == t + (first + 1) * 900 <= row["end"])
        side = row["side"]
        for mode in row["family"].split("+"):
            require(mode not in found and (mode == "hold") == (d == side))
            found[mode] = i
        entry = high[i] if side == d else -low[i]
        st = low[i] if side == d else -max(high[first : i + 1])
        require(side * D(str(row["entry"])) == (ceil(D(str(entry)) / tick) + 1) * tick)
        require(side * D(str(row["stop"])) == (floor(D(str(st)) / tick) - 1) * tick)
        require(row["partial"] == float(r["partial" if side == d else "stop"]))
        expected_px = D(r["target"]) if side == d else 2 * D(r["stop"]) - D(r["entry"])
        require(D(str(row["target"])) == expected_px)
        e, y = D(str(row["entry"])), D(str(row["stop"]))
        require(bool(row["wide"]) == (abs(e - y) * 10000 >= 42 * (e + y)))
    require(found == expected)


def candidates(src, db, tape, extension, *, reconstruct=signals):
    grouped = defaultdict(list)
    for v in db.history:
        grouped[v["parent"]].append(v)
    with np.load(src / "frames.npz") as f:
        frames = dict(f)
    original = loadcsv(src / "signals.csv")
    reconstructed = reconstruct(src)
    if extension:
        for r in reconstructed:
            r["coverage"] = int(allowed(r))
    require(
        original
        == [
            {k: "" if v is None else str(v) for k, v in r.items()}
            for r in reconstructed
        ]
    )
    for r, j in zip(original, db.log, strict=True):
        n, s, t = r["period"], r["symbol"], int(r["end"])
        x = frames[n + "_" + s]
        tick = D(tape.meta[s]["tickSz"])
        price_test(r, x, tick)
        rows = grouped.pop(r["key"], [])
        require(j["count"] == len(rows))
        if not int(r["coverage"]):
            require(not rows and j["reason"] == "coverage")
            continue
        a, _ = tape.prices(n, s)
        prior = x[x[:, 0].searchsorted(t)]
        bar = a[slice(*a[:, 0].searchsorted([t - 900, t]))]
        if (
            min(bar[:, 3]) < prior[3]
            or max(bar[:, 2]) > prior[2]
            or bar[-1, 4] != prior[4]
        ):
            require(not rows and j["reason"] == "conflict")
        else:
            require(j["reason"] == "seen")
            check_parent(r, a, tick, rows)
    require(not grouped)


def clocks(db, tape, root, out, *, modes=MODES):
    d = root / "evidence"
    require(json.loads((d / "events.json").read_text()) == db.events)
    require(list(db.table.values()) == loadcsv(d / "plans.csv"))
    for name, rows in [("patterns", db.history), ("parents", db.log)]:
        require(
            loadcsv(d / (name + ".csv"))
            == [{k: "" if v is None else str(v) for k, v in r.items()} for r in rows]
        )
    audit = []
    observed = loadcsv(d / "clocks.csv")
    require(
        len(observed)
        == len(db.plans) * len(modes)
        == len({(r["mode"], r["key"]) for r in observed})
    )
    for v in observed:
        m, k = v["mode"], v["key"]
        p = db.plans[k]
        tick = tape.meta[p.symbol]["tickSz"]
        arm, t, reason, cap, fill = recheck(p, db.windows[k], "plain", tick)
        require(
            arm == p.end == int(v["arm"])
            and t == int(v["hit"])
            and reason == v["reason"]
        )
        same(v["cap"], cap)
        require(
            int(v["release"]) == (t + 60 if t else p.expiry)
            and bool(int(v["fill"])) == fill == (k in db.events[m])
        )
        if not fill:
            continue
        e = db.events[m][k]
        require(
            p.end <= t == e["entry_time"] < p.expiry
            and e["initial_stop"] == p.stop
            and p.side * (e["stop"] - p.stop) >= 0
            and e["half"] == p.partial
            and e["target"] == p.target
        )
        a, f = tape.prices(db.series[k], p.symbol)
        stamps = np.r_[
            t, f[(f[:, 0] > t) & (f[:, 0] < e["exit_end"]), 0], e["exit_end"] - 60
        ]
        require(np.max(np.diff(stamps)) <= 28800)
        cap = D(str(p.entry)) * (1 + p.side * D("0.0005")) / D(tick)
        same(e["entry"], D(tick) * (floor(cap) if p.side > 0 else ceil(cap)))
        same(
            fsum(x for _, _, x in postings(dict(e, qty=1), a, f, 1, 14)),
            e["stress_r"] * e["unit"],
        )
        if m == "early":
            guard(p, e, a, f, float(tick), "trail")
        if m in ("bar", "pair"):
            guard(p, e, a, f, float(tick), "bar")
        if m == "pair" and "bar" in db.events:
            inspect(p, e, db.events["bar"][k], a, f, 15, float(tick))
        if m == "bounce":
            inspect(p, e, db.events["plain"][k], a, f, 15, float(tick))
        audit.append(
            {
                "key": k,
                "mode": m,
                "net_r": e["stress_r"],
                "overrun": e["stress_overrun"],
                "ambiguous": e["ambiguous"],
                "wait": e.get("wait_reason", ""),
            }
        )
    export(out / "paths.csv", audit)
    print(
        "checked",
        len(db.log),
        Counter(r["reason"] for r in db.log),
        len(db.history),
        len(observed),
        len(audit),
        flush=True,
    )


def verify(src, root, folder="audit"):
    check_file(
        "attempt_protocol.json",
        "ca29af540bb7c7b46416f8a734f288044fadfb23d74509012b27d1d73cd9a461",
    )
    check_file(
        "attempt_extension.json",
        "324c507f32a786ba5aff1927c70258a2e4da2c4ef9eec5875446a821206b1c21",
    )
    check_file(
        "attempt_guard.json",
        "c2a6696c142b8929d1d45c8cc409928ae51137c4b2a2fd9e47fe40842df1739f",
    )
    check_file(
        "attempt_pair.json",
        "e01407bc439730d60ddda98c66081d5b83d3b7a8521ca071e2a74e9be4bfb84b",
    )
    samples = periods(src)
    books = {
        n: "stock" if n == "late" else "stock_transfer" for n in samples if n in STOCK
    }
    out = root / folder
    out.mkdir()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = prepare(tape, src)
        candidates(src, db, tape, samples == ("past", "middle", "late"))
        clocks(db, tape, root, out)
        if books:
            joint(
                root / "evidence",
                tape,
                db,
                out,
                modes=MODES,
                rules=QUEUE,
                selector=select,
                samples=tuple(books),
            )
        accounts(
            tape,
            db,
            root,
            out,
            periods=samples,
            books=books,
            queues=QUEUE,
            rules=RULES,
            baseline=reference,
            select=select,
            starts=starts,
        )


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
