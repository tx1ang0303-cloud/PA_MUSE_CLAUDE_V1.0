"""Exploratory attribution using logged peaks only. Never passed to order code."""

import sys
from pathlib import Path

from compare import export, loadcsv
from verify_minute import require
from wave71_audit import close


def capture(accounts, trades, out):
    results = []
    for k, acct in accounts.items():
        z = trades[k]
        for t in z:
            peak = float(t["peak"])
            net = float(t["net"])
            require(peak >= max(0, net) - 1e-8)
            close(float(t["back"]), peak - net if peak > 0 else 0)
        close(float(acct["back"]), sum(float(t["back"]) for t in z))
        for m in ("all", "crypto", "stock"):
            sample = [t for t in z if m == "all" or t["m"] == m]

            def band(t):
                if float(t["peak"]) <= 0:
                    return "flat"
                if float(t["net"]) >= 0:
                    return "kept"
                return "turned"

            for bucket in ("all", "flat", "turned", "kept"):
                q = [t for t in sample if bucket == "all" or band(t) == bucket]

                def total(name, rows=q):
                    return sum(float(t[name]) for t in rows)

                key = dict(
                    zip(
                        ("route", "pool", "entry_rule", "window", "mode", "arm"),
                        k,
                        strict=True,
                    )
                )
                results.append(
                    dict(
                        key,
                        market=m,
                        bucket=bucket,
                        fills=len(q),
                        net=total("net"),
                        peak=total("peak"),
                        back=total("back"),
                        pre_be=sum(int(t["be"]) == 0 for t in q),
                        tp=sum(int(t["tp"]) > 0 for t in q),
                        below_quarter=sum(
                            float(t["peak"]) < 0.25 * float(t["price_risk"]) for t in q
                        ),
                        risk=total("price_risk"),
                        lots100=sum(float(t["lots"]) >= 100 for t in q),
                        lots200=sum(float(t["lots"]) >= 200 for t in q),
                    )
                )
    export(out / "capture.csv", results)


if __name__ == "__main__":
    from regime79_audit import group, key

    study, out = map(Path, sys.argv[1:])
    capture(
        {key(r): r for r in loadcsv(study / "accounts.csv")},
        group(loadcsv(study / "trades.csv")),
        out,
    )
