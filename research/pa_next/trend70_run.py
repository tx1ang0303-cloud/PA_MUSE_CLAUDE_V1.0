"""Run frozen PA70 hypotheses and falsification cases; write reproducible ledgers."""

import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from compare import export
from trend70_account import account, stats
from trend70_data import CUT, LAST, RECENT, START, date, load
from trend70_path import path
from trend70_signals import orders

PERIODS = {
    "full": (START, LAST),
    "early": (START, CUT),
    "later": (CUT, LAST),
    "recent": (RECENT, LAST),
}
CASES = {
    "base": (14, 0, True, False),
    "stress": (19, 5, True, False),
    "cheap": (7, 0, True, False),
    "fixed": (14, 0, False, False),
    "guard": (14, 0, True, True),
    # Diagnostic added AFTER examining base giveback. Never select on it.
    "lots100": (14, 0, True, False, False, 100),
    "lots200": (14, 0, True, False, False, 200),
    "recover": (14, 0, True, False, True),
    "recover_stress": (19, 5, True, False, True),
}


def cohorts(ps, data, specs, out):
    rows = []
    detail = []
    for p in ps:
        z = path(p, float(specs[p.s]["tickSz"]), data[p.s])
        if not z.decision:
            continue
        fixed = path(p, float(specs[p.s]["tickSz"]), data[p.s], split=False)
        if z.decision != fixed.decision:
            raise ValueError("entry mismatch")
        detail.append(
            {
                "s": p.s,
                "m": p.m,
                "t": p.t,
                "kind": p.kind,
                "rank": p.rank,
                "side": p.side,
                "month": date(p.t)[:7],
                "raw": z.gross / p.R,
                "net": z.net / p.R,
                "fixed": fixed.net / p.R,
                "back": (z.high - z.net) / p.R if z.high > 0 else 0.0,
                "cut": int(z.trim == "defense"),
                "tp": int(z.tp > 0),
                "stop": z.tag,
                "gaps": z.gaps,
                "end": z.end,
            }
        )
    export(out / "cohort.csv", detail)
    for label, (lo, hi) in PERIODS.items():
        for kind in ("B", "H1", "H2"):
            for group in ("primary", "second"):
                for market in ("all", "crypto", "stock"):
                    batch = [
                        z
                        for z in detail
                        if lo <= z["t"]
                        and z["end"] <= hi
                        and z["kind"] == kind
                        and (z["rank"] <= 12) == (group == "primary")
                        and market in ("all", z["m"])
                    ]
                    if not batch:
                        continue

                    def avg(k, batch=batch):
                        return sum(z[k] for z in batch) / len(batch)

                    rows.append(
                        {
                            "period": label,
                            "kind": kind,
                            "group": group,
                            "market": market,
                            "n": len(batch),
                            "raw": avg("raw"),
                            "net": avg("net"),
                            "fixed": avg("fixed"),
                            "back": avg("back"),
                            "gaps": sum(z["gaps"] for z in batch),
                        }
                    )
    export(out / "cohort_summary.csv", rows)


def main(folder, out):
    data, specs, ranks = load(folder)
    ps = sorted(
        (
            p
            for s, (a, f) in data.items()
            for p in orders(s, specs[s], ranks, a)
            if p.t < LAST
        ),
        key=lambda p: p.key,
    )
    print(len(ps), Counter(p.kind for p in ps), flush=True)
    out.mkdir()
    export(out / "signals.csv", [asdict(p) for p in ps])
    cohorts(ps, data, specs, out)
    summaries = []
    details = []
    months = []
    rejects = []
    for kind in ("B", "H1", "H2"):
        for group in ("primary", "second"):
            subset = [
                p
                for p in ps
                if p.kind == kind and (p.rank <= 12) == (group == "primary")
            ]
            for period, (lo, hi) in PERIODS.items():
                for case, args in CASES.items():
                    key = {"period": period, "kind": kind, "group": group, "case": case}
                    trades, reject, curve = account(subset, data, specs, lo, hi, *args)
                    summaries.append({**key, **stats(trades, reject, curve, lo, hi)})
                    for reason, n in sorted(reject.items()):
                        rejects.append(dict(**key, reason=reason, n=n))
                    details.extend({**key, **z} for z in trades)
                    for mo in sorted({date(t)[:7] for t in range(lo, hi, 86400)}):
                        chunk = [z for z in trades if date(z["end"] - 1)[:7] == mo]
                        months.append(
                            dict(
                                **key,
                                month=mo,
                                n=len(chunk),
                                net=sum(z["net"] for z in chunk),
                            )
                        )
    for name, items in [
        ("summary", summaries),
        ("trades", details),
        ("months", months),
        ("reject", rejects),
    ]:
        export(out / (name + ".csv"), items)
    print("rows", len(details), len(summaries))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
