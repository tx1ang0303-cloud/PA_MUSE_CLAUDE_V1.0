"""Build all eligible alternative exits, including unselected requests."""

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from archive import TZ
from balance_study import StudyTape
from chain_study import load
from compare import export, loadcsv
from edge_study import flows
from harvest import MODES, apply, impulse
from legs_inputs import rates
from lock_sample import legs
from regime_study import replay
from stage_verify import path
from verify_minute import require


def build(src, bank, out):
    periods, _, events, pools = load(src, bank)
    table = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    modes = {k: {} for k in MODES}
    evidence = []
    with np.load(src / "frames.npz") as z:
        panels = dict(z)
    samples = []
    with StudyTape(src) as tape:
        tape.prices = lru_cache(None)(tape._fetch)
        for p in pools["focus"][0]:
            k, s = p.key, p.symbol
            b = panels[periods[k] + "_" + s]
            j = b[:, 0].searchsorted(p.extreme_end)
            strong = impulse(p, b[j - 2 : j + 1])
            evidence.append(dict(key=k, anchor=p.extreme_end, strong=int(strong)))
            a, f = tape.prices(periods[k], s)
            r = table[k]
            ref = events["staged"].get(k)
            if not ref:
                continue
            fees = rates(f, p.end)
            baseline = replay(
                p,
                r,
                tape.meta,
                {s} if r["cohort"] == "D" else set(),
                a,
                fees,
                rule="reserve",
                overlay="staged",
            )
            require(baseline == ref)
            for rule in MODES:
                mode = (
                    ("staged" if strong else "dual")
                    if rule == "adapt"
                    else "staged"
                    if rule == "drive"
                    else rule
                )
                v = apply(
                    p, ref, a, fees, float(tape.meta[s]["tickSz"]), mode, owner="system"
                )
                require(
                    v["entry_time"] == ref["entry_time"]
                    and v["exit_end"] <= ref["exit_end"]
                )
                require(
                    p.side * (v["stop"] - p.stop) >= 0
                    and not (v["trim"] and v["first"])
                )
                price = flows(v)
                path(dict(price, qty=1.0, net=v["net_r"] * v["unit"]), a, f, 1.0)
                modes[rule][k] = v
                if p.market != "stock":
                    continue
                for leg, t, px, kind in legs(v):
                    b = a[a[:, 0].searchsorted(t)]
                    require(b[0] == t and b[5] > 0)
                    samples.append(
                        dict(
                            key=k,
                            rule=rule,
                            leg=leg,
                            symbol=s,
                            time=t,
                            kind=kind,
                            px=px,
                            op=b[1],
                            high=b[2],
                            low=b[3],
                            close=b[4],
                            turnover=b[5],
                            trades_day=datetime.fromtimestamp(t, TZ).date().isoformat(),
                            book_day=datetime.fromtimestamp(t, timezone.utc)
                            .date()
                            .isoformat(),
                        )
                    )
    out.mkdir()
    (out / "events.json").write_text(json.dumps(modes, allow_nan=False))
    export(out / "sample.csv", samples)
    export(out / "drive.csv", evidence)
    print(
        len(modes["staged"]),
        len(samples),
        {k: sum(bool(r.get("early")) for r in v.values()) for k, v in modes.items()},
    )


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
