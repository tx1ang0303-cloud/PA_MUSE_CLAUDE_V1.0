"""Post hoc paired changes in complete months, separate from partial months."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from cluster89_engine import ARMS
from cluster89_post import ARMS as MORE
from cluster89_post import check
from compare import export, loadcsv
from trend70_data import date
from verify_minute import require
from wave71_audit import close


def main(main_path, extra_path, dest):
    check()
    dest.mkdir()

    def group(name):
        z = defaultdict(list)
        for path in (main_path, extra_path):
            for r in loadcsv(path / (name + ".csv")):
                if r["window"] in ("recent", "full") and r["mode"] in (
                    "base",
                    "stress",
                ):
                    z[r["pool"], r["window"], r["mode"], r["arm"]].append(r)
        return z

    accounts, days, months = map(group, ["accounts", "days", "months"])
    require(len(days) == 228 and days.keys() == accounts.keys() == months.keys())
    rng = np.random.default_rng(83)
    draws = ((rng.integers(0, 22, (20000, 8))[:, :, None] + np.arange(3)) % 22).reshape(
        20000, 24
    )[:, :22]
    out = []
    for k, rows in days.items():
        pool, w, mode, arm = k
        balances = defaultdict(float)
        prior = 500.0
        require(len(rows) == (679 if w == "full" else 91))
        for row in rows:
            x = float(row["equity"])
            balances[date(int(row["t"]) - 1)[:7]] += x - prior
            prior = x
        require(len(accounts[k]) == 1)
        close(prior - 500, float(accounts[k][0]["net"]))
        require(list(balances) == [r["month"] for r in months[k]])
        for m in months[k]:
            close(balances[m["month"]], float(m["net"]))
        origin = (
            "clock"
            if arm == "clock_pair"
            else "confirm"
            if arm == "confirm_pair"
            else "divide"
        )
        control = months[pool, w, mode, origin]
        require(list(balances) == [r["month"] for r in control])
        raw = np.array(list(balances.values()))
        inc = raw - np.array([float(r["net"]) for r in control])
        low = high = ""
        if w == "full":
            require(len(raw) == 23)
            part = slice(0, -1)
            low, high = np.percentile(inc[part][draws].sum(axis=1), [2.5, 97.5])
        else:
            require(len(raw) == 4)
            part = slice(1, -1)
        d = inc[part]
        out.append(
            {
                "pool": pool,
                "window": w,
                "mode": mode,
                "arm": arm,
                "against": origin,
                "complete": len(d),
                "positive": int(sum(raw[part] > 1e-8)),
                "net": sum(raw[part]),
                "delta": sum(d),
                "better": int(sum(d > 1e-8)),
                "worse": int(sum(d < -1e-8)),
                "low": low,
                "high": high,
                "partial": sum(raw) - sum(raw[part]),
                "partial_delta": sum(inc) - sum(d),
                "dec": raw[-1],
                "dec_delta": inc[-1],
            }
        )
    require({r["arm"] for r in out} == {*ARMS, *MORE})
    export(dest / "paired.csv", out)
    print(len(out), "accounts checked")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
