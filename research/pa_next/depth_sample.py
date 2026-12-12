"""Select a diagnostic sample from fixed prior paper ledgers. Never feed outcomes into sizing."""

import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from archive import TZ
from balance_study import StudyTape
from compare import export, loadcsv
from verify_minute import require


def legs(row):
    left = 1
    yield "entry", int(row["entry_time"]), float(row["entry"]), left
    if int(row["first"]):
        yield "first", int(row["first"]), float(row["half"]), 0.5
        left = 0.5
    yield "exit", int(row["exit_end"]) - 60, float(row["final_px"]), left


def sample(prev, dest):
    src = prev / "inputs21"
    result = prev / "results21"
    names = json.loads((result / "results.json").read_text())
    plans = {r["key"]: r for r in loadcsv(src / "universe.csv")}
    require(len(names) == 60)
    all_rows = {}
    labels = defaultdict(set)
    with StudyTape(src) as tape:
        for name in names:
            for r in loadcsv(result / (name + ".csv")):
                k = r["key"]
                s = r["symbol"]
                y = plans[k]["period"]
                a, _ = tape.prices(y, s)
                for leg, t, px, w in legs(r):
                    bar = a[a[:, 0].searchsorted(t)]
                    require(bar[0] == t and bar[5] > 0)
                    qty = w * float(r["qty"])
                    amount = qty * float(tape.meta[s]["ctVal"]) * px
                    share = amount / bar[5]
                    key = k, leg
                    if name == "G26_shared":
                        labels[key].add("G")
                    if share > 0.1:
                        labels[key].add("thin")
                    if r["market"] == "stock":
                        labels[key].add("stock")
                    if key in all_rows and qty <= all_rows[key]["qty"]:
                        continue
                    kind = (
                        "entry"
                        if leg == "entry"
                        else "first"
                        if leg == "first"
                        else r["reason"]
                    )
                    all_rows[key] = dict(
                        key=k,
                        leg=leg,
                        year=y,
                        symbol=s,
                        market=r["market"],
                        time=t,
                        kind=kind,
                        px=px,
                        qty=qty,
                        share=float(share),
                        largest=name,
                        op=float(bar[1]),
                        high=float(bar[2]),
                        low=float(bar[3]),
                        close=float(bar[4]),
                        turnover=float(bar[5]),
                        trades_day=datetime.fromtimestamp(t, TZ).date().isoformat(),
                        book_day=datetime.fromtimestamp(t, timezone.utc)
                        .date()
                        .isoformat(),
                    )
    for year in ("2025", "2026"):
        for leg in ("entry", "first", "exit"):
            pool = [
                k
                for k, v in all_rows.items()
                if v["year"] == year
                and v["leg"] == leg
                and v["market"] == "crypto"
                and k not in labels
            ]
            for k in sorted(
                pool, key=lambda k: hashlib.sha256(("/".join(k)).encode()).digest()
            )[:4]:
                labels[k].add("control")
    rows = [
        dict(all_rows[k], labels="+".join(sorted(label))) for k, label in labels.items()
    ]
    rows.sort(key=lambda r: (-r["share"], r["key"], r["leg"]))
    require(len(all_rows) == 4718 and sum("thin" in r["labels"] for r in rows) == 93)
    export(dest, rows)
    print(
        "selected",
        len(rows),
        "book days",
        len({(r["symbol"], r["book_day"]) for r in rows}),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("prev", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    sample(args.prev, args.dest)
