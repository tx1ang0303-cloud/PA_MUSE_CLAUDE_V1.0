"""Post-hoc 90-day rule. Only orders submitted after prior-day settlement may change."""

import sys
from hashlib import sha256
from pathlib import Path

from boost92_review import group
from climax98_signal import KINDS, check
from compare import export
from verify_minute import require
from wave71_rank import DAY, midnight


def history(seq, dt):
    vals = [
        (int(r["end"]), float(r["net"]))
        for r in seq
        if dt - 90 * DAY <= int(r["end"]) < dt
    ]
    net = sum(v for _, v in vals)
    best = max((v for _, v in vals), default=0.0)
    return {
        "closed": len(vals),
        "last": max((t for t, _ in vals), default=0),
        "net": net,
        "best_trade": best,
        "rank": net - best if len(vals) >= 5 and net - best > 1e-8 else 0.0,
    }


def choose(base, extra, gate, arm):
    if arm == "base":
        return base
    require(arm in ("all", "best"))
    out = {(p.s, p.t): p for p in base}
    for p in sorted(extra, key=lambda z: (z.t, -z.score, z.s, z.source)):
        scores = gate[midnight(p.initial)]
        qualified = scores[p.source] > 0
        if qualified and (
            arm == "all" or p.source == min(scores, key=lambda k: (-scores[k], k))
        ):
            out.setdefault((p.s, p.t), p)
    return sorted(out.values(), key=lambda p: (p.t, -p.score, p.s))


def main(study, books, dest):
    check()
    require(
        sha256(
            Path(__file__)
            .with_name("climax98_lag.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "8eb6345c5d95b7fdaabaec2b1b9dd23d08f79f290d15191fa5c04bb65b377b32"
    )
    dest.mkdir()
    trades = group(books, "trades")
    accounts = group(books, "accounts")
    windows = group(study, "windows")
    rows = []
    for (pool, w, m, _), seq in windows.items():
        if m != "base":
            continue
        ref = (
            w
            if pool == "paired"
            else "full"
            if pool in ("joint", "outside", "original")
            else "year"
        )
        for dt in range(int(seq[0]["lo"]), int(seq[0]["hi"]), DAY):
            for kind in KINDS:
                key = pool, ref, "stress", kind
                require(key in accounts)
                h = {
                    "pool": pool,
                    "window": w,
                    "t": dt,
                    "source": kind,
                    "reference": ref,
                }
                rows.append(h | history(trades[key], dt))
    export(dest / "history.csv", rows)
    print(len(rows))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
