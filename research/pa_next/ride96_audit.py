"""Second pass on saved records. Independent position cash, targets and stop timing."""

import json
import sys
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from boost92_data import load as annual
from boost92_review import group
from compare import export
from edge93_audit import bars, execution
from edge93_data import load as newer
from lock94_data import load as fresh
from pause95_data import load as side
from pause95_review import major
from ride96_trade import check
from trend91_data import load as transfer
from triangle88_minute import load
from triangle88_run import pairs
from value75_panel import panel
from verify_minute import require
from wave71_audit import close


def audit(z, raw, data, tick):
    a, f = data
    start, end, d, anchor, part, tr, be = map(
        int, [z[k] for k in ("start", "end", "side", "anchor", "part", "trigger", "be")]
    )
    price, u, take, initial = map(
        float, [z[k] for k in ("fill", "u", "partial", "stop")]
    )
    step = 60 if "minute" in z["mode"] else 900
    fee, slip = (0.0019, 1 - d * 0.0005) if "stress" in z["mode"] else (0.0014, 1.0)
    risk = d * (price - initial)
    v = z["arm"].split("_")[-1]
    far = bool(tr and v in ("far", "high"))
    n = 6 if far else 4
    target = round(d * ceil((price * d + n * risk) / tick - 1e-7) * tick, 12)
    close(float(z["final_target"]), target)
    if z["tag"] == "target":
        close(float(z["exit"]), target)
    moves = json.loads(z["moves"])
    if not tr:
        require(not moves)
        return 0
    require(v != "base" and start < tr < end and anchor <= start)
    tape = bars(a, start, end)
    b = tape[tape[:, 5] > 0]
    i = int(b[:, 0].searchsorted(tr)) - 1
    require(i >= 0 and b[i, 0] + step == tr)
    if far:
        require(z["trim"] == "take" and part <= tr and int(z["tp"]) == part)
        prev = round(d * ceil((price * d + 4 * risk) / tick - 1e-7) * tick, 12)
        require(np.max(d * b[: i + 1, 2 if d > 0 else 3]) < d * prev)
        if v == "far":
            require(not moves and tr == part)
            return 0
        require(d * (b[i, 4] - price) >= 3 * risk - 1e-10)
    else:
        require(tr - anchor == 82800 and not int(z["extended"]))
        if v == "wave":
            t = tr - tr % 900
            x = bars(raw, t - 14400, t)
            require(len(x) == 16 and min(x[:, 5]) > 0)
            if d == 1:
                require(
                    min(x[8:, 3]) > min(x[:8, 3])
                    and x[-1, 4] > max(max(x[:8, 2]), x[8, 1])
                )
            else:
                require(
                    max(x[8:, 2]) < max(x[:8, 2])
                    and x[-1, 4] < min(min(x[:8, 3]), x[8, 1])
                )
        cap = anchor + (86400 if v == "guard" else 259200)
        if end > cap:
            require(not np.any((b[:, 0] >= cap - step) & (b[:, 0] < end - step)))
        if z["tag"] == "time":
            require(end >= cap)
    require(moves and moves[0][0] == tr)
    size = np.full(len(b), u)
    if part:
        size[b[:, 0] + step >= part] = 0.5 * u
    cash = (u - size) * (d * (take - price) - fee * take) - u * fee * price
    for t, rate in bars(f, start + 1, end):
        j = int(b[:, 0].searchsorted(t))
        cash[j:] -= d * rate * b[j - 1, 4] * u * (0.5 if part and t >= part else 1.0)
    fav = b[:, 2 if d > 0 else 3].copy()
    if int(z["intrabar"]):
        fav[0] = d * max(d * price, d * b[0, 4])
    peaks = np.maximum.accumulate(cash + size * (d * (fav - price) - fee * fav))
    old_stop = initial
    prior_time = 0
    for at, old, new, goal, h, marked, paid, q in moves:
        require(prior_time < at < end and (at == tr or at % 900 == 0))
        prior_time = at
        j = int(b[:, 0].searchsorted(at)) - 1
        require(
            b[j, 0] + step == at
            and d * (new - old) >= 0
            and d * (old - old_stop) >= -1e-9
        )
        now = b[j, 4]
        close(q, size[j])
        close(paid, cash[j])
        close(h, peaks[j])
        close(marked, cash[j] + size[j] * (d * (now - price) - fee * now))
        if at == tr and not far:
            require(marked >= 0.5 * risk * u - 1e-9)
        due = peaks[j] * (0.75 if far else 0.5) + 0.0001 * price * size[j]
        close(goal, due)
        protected = cash[j] + size[j] * (d * (new * slip - price) - fee * new * slip)
        require(protected >= due - 1e-8 and d * (now - new) >= tick * 0.999999)
        if new != old:
            require(protected - due < tick * size[j] * slip * (1 - d * fee) + 1e-8)
        close(new, round(new / tick) * tick)
        old_stop = new
        future = b[j + 1 :]
        hits = future[d * future[:, 3 if d > 0 else 2] <= d * new]
        if len(hits):
            require(
                hits[0, 0] + step == end
                and z["tag"] in ("protected", "stop", "gap_stop", "crossed")
            )
            require(
                d * (float(z["exit"]) - d * min(d * hits[0, 1], d * new) * slip)
                >= -1e-9
            )
    require(d * (float(z["floor"]) - old_stop) >= -1e-9)
    if z["arm"].startswith("stock_") and z["m"] == "stock" and not far:
        limit = min(x for x in (part, be, end) if x)
        held = (b[:, 0] + step >= tr) & (b[:, 0] + step < limit)
        px = moves[0][2] * slip
        require(
            np.all(
                cash[held] + u * (d * (px - price) - fee * px)
                >= u * price * 0.0005 - 1e-8
            )
        )
    return len(moves)


def main(parent, folder, books, dest):
    check()
    dest.mkdir()
    data, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    sig = group(folder / "seed", "signals")
    keys = group(folder / "seed", "windows")
    names = sorted({z["s"] for k, seq in sig.items() if "minute" in k[2] for z in seq})
    minute = load(
        parent, folder / "minutes", data, [SimpleNamespace(s=s, t=0) for s in names]
    )
    extra = {w: d for w, _, d, *_ in pairs(parent)}
    other = {
        "transfer": transfer(folder / "external"),
        "annual": annual(folder / "year22"),
        "next": newer(folder / "year23"),
        "fresh": fresh(folder / "year24"),
        "side": side(folder / "side22"),
    }
    summary = []
    pairs0 = group(books, "pairs")
    fills = group(books, "trades")
    for key, rows in group(books, "accounts").items():
        pool, w, m, arm = key
        r = rows[0]
        sk = pool, w, m, "stock" if arm.startswith("stock_") else "bank"
        seq = sig[sk]
        lookup = {(z["s"], z["t"]): z for z in seq}
        require(
            len(seq) == len(lookup) == int(keys[sk][0]["n"]) and int(r["slots"]) <= 5
        )
        raw = extra[w] if pool == "paired" else other.get(pool, data)
        d = minute if "minute" in m else raw
        moves = signals = 0
        for z in fills[key]:
            s = z["s"]
            tick = float(specs[s]["tickSz"])
            execution(z, lookup[s, z["t"]], d[s][0], tick)
            try:
                moves += audit(z, raw[s][0], d[s], tick)
            except Exception as exc:
                raise ValueError((key, s, z["start"], z["trigger"], z["end"])) from exc
            signals += int(int(z["trigger"]) > 0)
        require(
            int(r["fills"]) == len(fills[key])
            and signals == int(r["triggers"])
            and int(r["moved"]) == moves
        )
        p = pairs0[key][0]
        valid = (
            float(r["change_net"]) > 1e-8
            and float(r["change_dd"]) <= 1e-8
            and float(r["change_back"]) <= 1e-8
            and float(r["change_worst"]) >= -1e-8
            and int(p["worse"]) == 0
        )
        summary.append({**r, **p, "major": int(major(pool, w, m)), "pass": int(valid)})
    require(len(summary) == 870)
    export(dest / "review.csv", summary)
    print(
        "books, fills, interventions, floor records",
        len(summary),
        *[sum(int(r[k]) for r in summary) for k in ("fills", "triggers", "moved")],
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
