from datetime import date
from pathlib import Path
from statistics import median

from compare import export, loadcsv
from verify_minute import require, same


def check_periods(src, output, dest):
    directory = output / "all"
    periods = loadcsv(directory / "periods.csv")
    starts = {
        (row["variant"], row["trial"], row["start"]): row
        for row in loadcsv(directory / "starts.csv")
        if int(row["fee"]) == 14
    }
    prior = {row["start"]: row for row in loadcsv(src / "pa42_months.csv")}
    totals = []
    require(len(periods) == 1824 and len(starts) == 944 and len(prior) == 58)
    for variant, trial in sorted({k[:2] for k in starts}):
        for months in (1, 3):
            rows = [
                r
                for r in periods
                if (r["variant"], r["trial"], int(r["months"]))
                == (variant, trial, months)
            ]
            require(len(rows) == len({r["start"] for r in rows}) == 59 - months)
            for i, r in enumerate(rows):
                a, b = map(date.fromisoformat, (r["start"], r["end"]))
                k = 2022 * 12 + 1 + i
                require(
                    a == date(k // 12, k % 12 + 1, 1)
                    and b == date((k + months) // 12, (k + months) % 12 + 1, 1)
                )
                expected = sum(
                    7 for gap in [date(2022, 4, 1), date(2024, 7, 1)] if a <= gap < b
                )
                require(expected == int(r["days_missing"]))
                same(float(r["net"]), 5 * float(r["pct"]))
                require(
                    0 <= int(r["open_count"]) <= int(r["n"]) and float(r["dd"]) >= 0
                )
                if months == 1 and (variant, trial) == ("reference", "base"):
                    x = prior[r["start"]]
                    same(x["fresh"], r["net"])
                    same(x["open_count"], r["open_count"])
                    same(x["fills"], r["n"])
                if r["end"] == "2026-12-01":
                    s = starts[variant, trial, r["start"]]
                    for name in ("n", "net", "stock"):
                        same(r[name], s[name])
            complete = [r for r in rows if int(r["days_missing"]) == 0]
            changes = [float(r["pct"]) for r in complete]
            totals.append(
                {
                    "variant": variant,
                    "trial": trial,
                    "months": months,
                    "windows": len(complete),
                    "active": sum(int(r["n"]) > 0 for r in complete),
                    "positive": sum(x > 1e-9 for x in changes),
                    "negative": sum(x < -1e-9 for x in changes),
                    "over20": sum(x >= 20 for x in changes),
                    "median_pct": median(changes),
                    "min_pct": min(changes),
                    "max_pct": max(changes),
                    "worst_dd": max(float(r["dd"]) for r in complete),
                }
            )
    export(dest / "periods_summary.csv", totals)
    print("Verified", len(periods), "fixed windows including 58 prior control months")


if __name__ == "__main__":
    import sys

    check_periods(*map(Path, sys.argv[1:]))
