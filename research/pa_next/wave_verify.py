"""Independent reconstruction of 5-minute bars, pivots and the guard clock."""

import sys
from decimal import ROUND_CEILING, ROUND_FLOOR
from decimal import Decimal as D
from functools import lru_cache
from pathlib import Path

import numpy as np

from attempt_study import periods
from attempt_verify import candidates, check_file, clocks
from balance_study import StudyTape
from compare import export, loadcsv
from follow_verify import guard
from path_verify import accounts
from session_queue import joint
from session_setup import signals
from session_study import STOCK
from verify_minute import require, same
from wave_inputs import eligible, observations, ranks
from wave_study import MODES, QUEUE, RULES, control, create, select


def rank_check(src, tape):
    rows = loadcsv(src / "ranking.csv")
    with (
        np.load(src / "ranking_inputs.npz") as f,
        np.load(src / "frames.npz") as frames,
    ):
        require([{k: str(v) for k, v in r.items()} for r in ranks(f)] == rows)
        require(all(int(r["last"]) <= int(r["start"]) for r in rows))
        keep = eligible(rows)
        require(set(keep) == set(tape.meta) == {k[5:] for k in frames.files})
        for s in keep:
            stream = np.concatenate([f[k] for k in sorted(f.files) if k[5:] == s])
            require(np.array_equal(frames["late_" + s], stream))


def rederive(e, a, tick):
    d = e["side"]
    i, j = a[:, 0].searchsorted([e["entry_time"] + 60, e["exit_end"] - 60])
    raw = a[i:j]
    wanted = []
    last = 0
    td = D(str(tick))
    for ix in np.flatnonzero(raw[:, 0] % 300 == 0):
        block = raw[ix : ix + 5]
        if (
            len(block) != 5
            or block[-1, 0] - block[0, 0] != 240
            or min(block[:, 5]) <= 0
        ):
            continue
        stamp = int(block[-1, 0] + 60)
        if stamp != last + 300:
            bars = []
            trend = False
            start = None
            low = None
            origin = 0
        last = stamp
        o, h, l, c = [
            D(str(v))
            for v in (
                d * block[0, 1],
                max(d * block[:, 2 if d == 1 else 3]),
                min(d * block[:, 3 if d == 1 else 2]),
                d * block[-1, 4],
            )
        ]
        proposal = None
        if bars:
            po, ph, pl, pc = bars[-1]
            ceiling = max(b[1] for b in bars[origin:])
            if start is None:
                if l < pl or c < pc:
                    start = len(bars)
            elif c > max(ceiling, o):
                low = min([b[2] for b in bars[start:]] + [l])
                start = None
                v = d * low - d * td
                if v > 0:
                    proposal = float(
                        td
                        * (v / td).to_integral_value(
                            rounding=ROUND_FLOOR if d > 0 else ROUND_CEILING
                        )
                    )
            trend = trend or (
                pc > po and c > o and c > ph and pc - pl >= ph - pc and c - l >= h - c
            )
            broken = low is not None and c < low
            stale = len(bars) - origin >= 3 and max(
                b[1] for b in bars[origin:-2]
            ) >= max(bars[-2][1], ph, h)
            if broken or stale or len(bars) > 1 and bars[-2][3] > pc > c:
                trend = False
            if broken:
                origin = len(bars)
                start = low = None
        bars.append((o, h, l, c))
        wanted.append((stamp, int(trend), proposal))
    raises = 0
    skips = set()
    prior = e["initial_stop"]
    for v, (t, strong, proposal, old, new) in zip(wanted, e["wave_steps"], strict=True):
        require(v == (t, strong, proposal) and d * (old - prior) >= 0)
        best = (
            max([old, proposal], key=lambda x: d * x)
            if proposal and proposal > 0
            else old
        )
        require(best == new)
        prior = new
        raises += int(new != old)
        if strong and t % 900 == 0:
            skips.add(t)
    require(raises == e["wave_raised"] and len(skips) == e["wave_strong"])
    return skips


def inspect_waves(db, tape, out):
    stats = []
    for k, p in db.plans.items():
        a, f = tape.prices(db.series[k], p.symbol)
        tick = float(tape.meta[p.symbol]["tickSz"])
        r = db.table[k]
        if "double" in r["family"]:
            w = a[(a[:, 0] >= p.end - 1800) & (a[:, 0] < p.end)]
            q = D(str(w[-1, 4]))
            hi = D(str(w[-15:, 2].max()))
            lo = D(str(w[-15:, 3].min()))
            good = (
                (q > D(str(max(w[:15, 2]))) and q - lo >= 3 * (hi - q))
                if p.side == 1
                else (q < D(str(min(w[:15, 3]))) and hi - q >= 3 * (q - lo))
            )
            require(int(r["decisive"]) == int(min(w[:, 5]) > 0 and good))
        if k not in db.events["plain"]:
            continue
        for mode in ("pair", "swing_stop", "adaptive"):
            e = db.events[mode][k]
            if e["wait_start"]:
                t = e["wait_start"]
                require(
                    t % 900 == 0
                    and e["entry_time"] + 900 <= t < e["wait_end"] <= e["exit_end"]
                )
                gap = p.side * (e["wait_stop"] - (e["wait_old"] + e["wait_px"]) / 2)
                same(a[a[:, 0].searchsorted(t), 1], e["wait_px"])
                require(-1e-10 <= gap - 0.0005 * e["entry"] <= tick + 1e-10)
                require(
                    p.side * (e["wait_stop"] - e["wait_old"]) > 0
                    and p.side * (e["stop"] - e["wait_stop"]) >= 0
                )
            if mode == "pair":
                continue
            ignored = rederive(e, a, tick)
            if mode == "adaptive":
                guard(p, e, a, f, tick, "bar", ignored=ignored)
            stats.append(
                {
                    "key": k,
                    "mode": mode,
                    "bars": len(e["wave_steps"]),
                    "raised": e["wave_raised"],
                    "ignored": len(ignored),
                    "wait": e["wait_reason"],
                }
            )
    export(out / "waves.csv", stats)


def wallets(root, tape, db, out, samples, books):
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
        baseline=control,
        select=select,
        starts=db.starts,
    )


def verify(src, root, folder="audit"):
    check_file(
        "wave_protocol.json",
        "cf7091c119eb91210545d32173f2d3aee7ca1b62b8be03881eb6d41d82920532",
    )
    samples = periods(src)
    books = {
        n: "stock" if n == "late" else "stock_transfer" for n in samples if n in STOCK
    }
    out = root / folder
    out.mkdir()
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        db = create(tape, src)
        rolling = (src / "ranking.csv").is_file()
        if rolling:
            rank_check(src, tape)
        candidates(
            src,
            db,
            tape,
            samples == ("past", "middle", "late"),
            reconstruct=observations if rolling else signals,
        )
        clocks(db, tape, root, out, modes=MODES)
        inspect_waves(db, tape, out)
        wallets(root, tape, db, out, samples, books)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]), *sys.argv[3:])
