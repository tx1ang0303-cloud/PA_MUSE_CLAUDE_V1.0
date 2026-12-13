"""Execute the predeclared cases separately. All values are simulated USDT."""

import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from compare import export
from trend70_data import date, load
from trend70_run import PERIODS
from wave71_book import run
from wave71_rank import DAY, screen
from wave71_trade import Rule

CASES = {
    "main": Rule(),
    "stress": Rule(fee=19, slip=5),
    "late": Rule(early=False),
    "short": Rule(timeout=DAY),
    "fixed": Rule(fixed=True),
    "queue": Rule(replace=False),
}


def stats(b):
    z = b.trades
    months = defaultdict(float)
    codes = defaultdict(float)
    for day in b.days:
        months[date(day["t"] - 1)[:7]] += day["change"]
    for h in z:
        codes[h["s"]] += h["net"]

    def total(k):
        return sum(v[k] for v in z)

    def n(k):
        return sum(bool(v[k]) for v in z)

    net = total("net")
    before = sum(v["net"] for v in z if v["m"] == "crypto")
    streak = longest = 0
    for v in z:
        streak = 0 if v["net"] >= 0 else streak + 1
        longest = max(longest, streak)
    info = {
        "candidates": len(z) + sum(b.reasons.values()),
        "fills": len(z),
        "slots": b.maxslots,
        "replaced": b.reasons["replace"],
        "win": sum(v["net"] > 0 for v in z),
        "crypto": sum(v["m"] == "crypto" for v in z),
        "crypto_net": before,
        "stock_net": net - before,
        "gross": total("gross"),
        "fee": total("fees"),
        "funding": total("funding"),
        "net": net,
        "pct": net / 5,
        "dd": b.dd,
        "months": len(months),
        "positive": sum(v > 0 for v in months.values()),
        "exmonth": net - max(months.values()),
        "exsymbol": net - max(codes.values(), default=0),
        "worst": min((v["net"] for v in z), default=0.0),
        "streak": longest,
        "back": total("back"),
        "be": n("be"),
        "tp": n("tp"),
        "defense": sum(v["trim"] == "defense" for v in z),
        "be_loss": sum(bool(v["be"]) and v["net"] < -1e-8 for v in z),
        "tp_loss": sum(bool(v["tp"]) and v["net"] < -1e-8 for v in z),
        "over": sum(v["net"] + v["risk"] < -1e-8 for v in z),
        "gaps": total("gaps"),
        "hours": sum(v["end"] - v["start"] for v in z) / max(len(z), 1) / 3600,
    }
    return info, months


def main(folder, dest):
    data, specs, ranks = load(folder)
    plans = screen(data, specs, ranks)
    print("ideas", Counter(p.kind for p in plans), flush=True)
    rates = {s: dict(f) for s, (_, f) in data.items()}
    dest.mkdir()
    export(dest / "signals.csv", list(map(asdict, plans)))
    rows = defaultdict(list)
    for kind in ("P", "M", "B"):
        subset = [p for p in plans if p.kind == kind]
        for period, (lo, hi) in PERIODS.items():
            for case, rule in CASES.items():
                tags = {"kind": kind, "period": period, "case": case}
                book = run(subset, data, specs, rates, rule, lo, hi)
                info, months = stats(book)
                rows["summary"].append({**tags, **info})
                rows["trades"].extend({**tags, **z} for z in book.trades)
                rows["months"].extend(
                    dict(**tags, month=m, net=v) for m, v in months.items()
                )
                rows["reject"].extend(
                    dict(**tags, reason=k, n=v) for k, v in sorted(book.reasons.items())
                )
                if case == "main":
                    rows["days"].extend({**tags, **z} for z in book.days)
                    rows["orders"].extend(
                        {
                            **tags,
                            "base": "",
                            "nominal": "",
                            "risk": "",
                            "reserve": "",
                            **z,
                        }
                        for z in book.log
                    )
        print("finished", kind, flush=True)
    for k, seq in rows.items():
        export(dest / (k + ".csv"), seq)
    print({k: len(v) for k, v in rows.items()})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
