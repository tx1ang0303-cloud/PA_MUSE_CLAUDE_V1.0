"""Search for counterexamples outside earlier fills; isolated trades only."""

import sys
from hashlib import sha256
from pathlib import Path

from boost92_data import load as annual
from boost92_review import group
from climax98_data import load as year24
from climax98_signal import KINDS, scan
from compare import export, loadcsv
from edge93_audit import peak
from edge93_data import load as newer
from edge93_signal import Trade
from floor72_run import MAIN
from lock94_data import load as fresh
from pause95_data import load as side
from pause95_stock import unpack
from quality97_data import load as blind
from recover100_audit import quote_check
from recover100_cooldown import Extension, check
from swing87_engine import policy
from swing87_more import strings
from tranche90_audit import inspect
from trend70_account import size
from trend70_data import date
from trend91_data import load as transfer
from value75_panel import panel, rank
from verify_minute import require
from wave71_audit import close


def trial(p, specs, data, rates, rule, hi, variant):
    spec = specs[p.s]
    tick = float(spec["tickSz"])
    a, f = data[p.s]
    quantity = size(p, spec, 500.0, 0.0, 0.0)
    if not quantity:
        return "budget", None
    z = (
        Trade(p, rule, tick, quantity, specs=specs)
        if not variant
        else Extension(p, rule, tick, quantity, specs=specs, variant="unwind")
    )
    i = int(a[:, 0].searchsorted(p.t))
    for t in range(p.t, hi, rule.bar):
        if not z.start and t >= p.initial + 28800:
            return "expiry", None
        real = i < len(a) and a[i, 0] == t
        z.step(t, a[i] if real else None, rates.get(t, 0.0), t + rule.bar == hi)
        i += int(real)
        if not z.tag:
            continue
        if not z.start:
            return z.tag, None
        row = z.ledger()
        if variant:
            r = {
                **strings(row),
                "arm": "brake_bank",
                "mode": "base" if rule.fee == 14 else "stress",
            }
            quote_check(r, "unwind", rule.bar, rule.fee / 10000, tick, a, rates)
            peak(r, a, f)
            inspect(r, spec, a, (a, f), {})
        return z.tag, row
    return "end", None


def cohort(parent, folder, pool, windows, signals, known):
    raw, specs, _ = panel(parent / "raw/baseline", parent / "raw/outside", "joint")
    if pool == "transfer":
        raw = transfer(folder / "external")
    if pool == "annual":
        raw = annual(folder / "year22")
    if pool == "next":
        raw = newer(folder / "year23")
    if pool == "fresh":
        raw = fresh(folder / "year24")
    if pool == "side":
        raw = side(folder / "side22")
    if pool == "side23":
        raw = blind(folder / "side23")
    if pool == "side24":
        raw = year24(folder / "side24")

    w = "full" if pool == "joint" else "year"
    k = pool, w, "base", "bank"
    info = windows[k][0]
    lo, hi = int(info["lo"]), int(info["hi"])
    parent_plans = [unpack(z) for z in signals[k]]
    extra = scan(raw, specs, rank(raw, specs), lo, hi)
    plans = parent_plans + extra
    require(all(lo <= p.t < hi for p in plans))
    rates = {s: dict(v) for s, (_, v) in raw.items()}
    rows = []
    for mode in ("base", "stress"):
        rule = policy("clock", plans, dict(MAIN[mode]))
        for p in plans:
            original, v = trial(p, specs, raw, rates[p.s], rule, hi, False)
            current, u = trial(p, specs, raw, rates[p.s], rule, hi, True)
            require(bool(u) == bool(v))
            r = {
                "pool": pool,
                "mode": mode,
                "s": p.s,
                "t": p.t,
                "day": date(p.t),
                "source": p.source,
                "side": p.side,
                "extra": int(p.source in KINDS),
                "known": int((p.s, date(p.t)) in known),
                "base_exit": original,
                "exit": current,
                "start": 0,
                "paid": 0.0,
                "fill": 0.0,
                "base_end": 0,
                "new_end": 0,
                "base_net": 0.0,
                "new_net": 0.0,
                "change": 0.0,
                "old_back": 0.0,
                "new_back": 0.0,
                "base_peak": 0.0,
                "new_peak": 0.0,
                "defended": 0,
                "posted": 0,
                "hit": 0,
                "ties": 0,
                "quotes": "[]",
                "px": 0.0,
            }
            if u:
                require(
                    all(
                        u[key] == v[key]
                        for key in (
                            "start",
                            "fill",
                            "lots",
                            "u",
                            "risk",
                            "part",
                            "partial",
                            "half_net",
                            "trim",
                        )
                    )
                )
                hit = int(u["action"] == "rest")
                if not hit:
                    require(u["end"] == v["end"] and current == original)
                    close(u["net"], v["net"])
                r.update(
                    start=v["start"],
                    paid=v["half_net"],
                    fill=v["fill"],
                    base_end=v["end"],
                    new_end=u["end"],
                    base_net=v["net"],
                    new_net=u["net"],
                    change=u["net"] - v["net"],
                    old_back=v["back"],
                    new_back=u["back"],
                    base_peak=v["peak"],
                    new_peak=u["peak"],
                    defended=int(v["trim"] == "defense"),
                    posted=int(u["quotes"] != "[]"),
                    hit=hit,
                    ties=u["ties"],
                    quotes=u["quotes"],
                    px=u["rebound_px"],
                )
            else:
                require(current == original)
            rows.append(r)
    print(pool, len(rows), sum(r["hit"] for r in rows), flush=True)
    return rows


def main(parent, folder, study, checked, dest):
    check()
    require(
        sha256(
            Path(__file__)
            .with_name("recover100_expand.txt")
            .read_text(encoding="utf8")
            .encode()
        ).hexdigest()
        == "2d7d10ca39fbc5d66eb745356b9239a8d2e0b401a3b741d188ecda605a4d53a2"
    )
    known = {
        (r["s"], date(int(r["t"])))
        for r in loadcsv(checked / "details.csv")
        if r["arm"] == "unwind" and r["action"] == "rest"
    }
    require(len(known) == 7)
    windows = group(study, "windows")
    signals = group(study, "signals")
    rows = []
    for pool in (
        "joint",
        "transfer",
        "annual",
        "next",
        "fresh",
        "side",
        "side23",
        "side24",
    ):
        rows.extend(cohort(parent, folder, pool, windows, signals, known))
    dest.mkdir()
    export(dest / "independent.csv", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
