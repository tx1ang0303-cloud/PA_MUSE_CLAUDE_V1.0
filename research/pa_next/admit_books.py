"""Every equity-linked primary fill in both 2026 panels, including exits."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from admit_study import label
from archive import TZ
from balance_study import StudyTape
from compare import export, loadcsv
from depth_extract import DELAYS
from depth_public import tasks
from depth_sample import legs
from depth_study import analyse, impact, marks, summarize
from verify_minute import require


def orders(main):
    for case in ("whole", "recent"):
        for r in loadcsv(main / (label(case, "focus") + ".csv")):
            if r["market"] == "stock":
                require(not int(r["trim"]))
                yield case, r


def make(src, main, sample):
    data = []
    with StudyTape(src) as tape:
        for case, r in orders(main):
            s = r["symbol"]
            y = "2026" if case == "whole" else case
            a, _ = tape.prices(y, s)
            for leg, t, px, w in legs(r):
                bar = a[a[:, 0].searchsorted(t)]
                require(bar[0] == t and bar[5] > 0)
                qty = w * float(r["qty"])
                kind = r["reason"] if leg == "exit" else leg
                data.append(
                    dict(
                        key=r["key"],
                        leg=leg,
                        year=y,
                        symbol=s,
                        market=r["market"],
                        time=t,
                        kind=kind,
                        px=px,
                        qty=qty,
                        share=qty * float(tape.meta[s]["ctVal"]) * px / bar[5],
                        labels=case,
                        op=bar[1],
                        high=bar[2],
                        low=bar[3],
                        close=bar[4],
                        turnover=bar[5],
                        trades_day=datetime.fromtimestamp(t, TZ).date().isoformat(),
                        book_day=datetime.fromtimestamp(t, timezone.utc)
                        .date()
                        .isoformat(),
                    )
                )
    export(sample, data)
    print(len(data), "legs", len(tasks(sample)), "archives")


def review(src, main, depth, out):
    from depth_verify import audit_one
    from floor_probe import readplan

    out.mkdir()
    make(src, main, out / "sample.csv")
    plans = {r["key"]: r for r in loadcsv(src / "plans.csv")}
    meta = json.loads((src / "specs.json").read_text())
    records = json.loads(depth.read_text())
    require([r["row"] for r in records] == loadcsv(out / "sample.csv"))
    books = {}
    detail = []
    for rec in records:
        r = rec["row"]
        detail.extend(analyse(rec, plans, meta))
        for lag, shot in zip(DELAYS, rec["shots"], strict=True):
            require(shot["symbol"] == r["symbol"])
            books[r["key"], r["leg"], lag] = shot
    require(len(books) == len(records) * len(DELAYS))
    export(out / "quotes.csv", detail)
    results = {}
    for case in ("whole", "recent"):
        trades = [r for panel, r in orders(main) if panel == case]
        results[case] = {}
        for lag in DELAYS:
            sub = [r for r in detail if r["lag"] == lag and r["labels"] == case]
            info = dict(market=summarize(sub))
            for t in trades:
                k = t["key"]
                seq = [books[k, part, lag]["at"] for part, _, _, _ in legs(t)]
                require(all(b > a for a, b in zip(seq, seq[1:])))
            for variant in ("", "_fresh", "_guard"):
                rows = [
                    marks(
                        t,
                        lag,
                        books,
                        meta,
                        variant != "",
                        readplan(plans[t["key"]]) if variant == "_guard" else None,
                    )
                    for t in trades
                ]
                path = out / (case + variant + "_" + str(lag) + ".csv")
                export(path, rows)
                for t, r in zip(trades, loadcsv(path), strict=True):
                    audit_one(
                        t, r, variant, plans[t["key"]], meta[t["symbol"]], books, lag
                    )
                info[variant.lstrip("_") or "raw"] = impact(rows)
            results[case][lag] = info
    (out / "report.json").write_text(json.dumps(results, indent=1, allow_nan=False))
    print("checked", len(books), "observations")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("src", "main", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--depth", type=Path)
    a = cli.parse_args()
    if a.depth:
        review(a.src, a.main, a.depth, a.dest)
    else:
        make(a.src, a.main, a.dest)
