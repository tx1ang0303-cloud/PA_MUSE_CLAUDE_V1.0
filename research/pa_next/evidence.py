"""Fixed diagnostic periods; overlap of simultaneous trades is retained."""

import math

from archive import utc

BINS = [utc("2026-" + s + "-01") // 1000 for s in ("02", "05", "07", "09")] + [
    utc("2026-11-30") // 1000
]


def stats(rows):
    rows = sorted(rows, key=lambda x: x["exit_end"])
    result = dict(n=len(rows))
    if not rows:
        return result
    for k in (
        "net",
        "stress",
        "net_r",
        "stress_r",
        "gross_r",
        "cost_r",
        "carry_r",
        "giveback_r",
        "peak_r",
    ):
        result[k] = math.fsum(float(e[k]) for e in rows)
    for k in ("ambiguous", "missing", "red", "overrun", "stress_overrun"):
        result[k] = sum(e[k] for e in rows)
    result.update(
        positive=sum(e["net"] > 0 for e in rows),
        peak_positive=sum(e["peak_r"] > 0 for e in rows),
        scale=sum(e["first"] > 0 for e in rows),
        target=sum(e["reason"].endswith("target") for e in rows),
        worst_r=min(e["net_r"] for e in rows),
        worst=min(e["net"] for e in rows),
    )
    peak = eq = 500.0
    dd = 0.0
    for x in rows:
        eq += x["net"]
        peak = max(eq, peak)
        dd = max(dd, 1 - eq / peak)
    result["closed_dd"] = dd
    return result


def assess(rows):
    report = {"total": stats(rows)}
    for i, (a, b) in enumerate(zip(BINS, BINS[1:])):
        report["block" + str(i + 1)] = stats([r for r in rows if a <= r["signal"] < b])
    for field, values in [("market", ("crypto", "stock")), ("pool", ("core", "extra"))]:
        for value in values:
            report[value] = stats([r for r in rows if r[field] == value])
    failed = [
        k
        for k, m in report.items()
        if m["n"] < 30 or min(m.get("stress", 0), m.get("net", 0)) <= 0
    ]
    for i in range(2, 12):
        start = utc(f"2026-{i:02}-01") // 1000
        end = utc(f"2026-{i + 1:02}-01") // 1000
        report[f"m{i:02}"] = stats([r for r in rows if start <= r["signal"] < end])
    for name in ("range", "trend"):
        report[name] = stats(
            [e for e in rows if (e["setup"] == "range_failure") == (name == "range")]
        )
    return dict(failed=failed, sections=report)


def paired(base, alternatives, payoff):
    out = {}
    for mode in alternatives:
        rows = []
        for r in base:
            e = payoff(r["key"], mode)
            if not e or e["entry"] != r["entry"] or e["entry_time"] != r["entry_time"]:
                raise AssertionError("changed entry")
            rows.append(
                dict(e, net=e["net_r"] * r["risk"], stress=e["stress_r"] * r["risk"])
            )
        v = stats(rows)
        v.update(
            better=sum(b["net"] > a["net"] + 1e-10 for a, b in zip(base, rows)),
            worse=sum(b["net"] < a["net"] - 1e-10 for a, b in zip(base, rows)),
            lost_winners=sum(a["net"] > 0 >= b["net"] for a, b in zip(base, rows)),
            saved_losers=sum(a["net"] < 0 <= b["net"] for a, b in zip(base, rows)),
        )
        out[mode] = v
    return out
