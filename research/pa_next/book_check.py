"""Check the entry feasibility of preselected stop-order anomalies. No private endpoints."""

import argparse
import csv
import io
import json
import tarfile
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal as D
from pathlib import Path

from archive import TZ, retrieve, utc
from compare import export, loadcsv


def source(sym, day, kind, parent):
    if not sym.isalnum() or sym.upper() != sym or not sym.isascii():
        raise ValueError("symbol")
    suffix = "trades" if kind == 1 else "L2orderbook-400lv"
    name = f"{sym}-USDT-SWAP-{suffix}-{day}" + (".zip" if kind == 1 else ".tar.gz")
    path = parent / name
    if path.is_file():
        return path
    t = utc(day)
    params = urllib.parse.urlencode(
        dict(
            module=kind,
            instType="SWAP",
            instFamilyList=sym + "-USDT",
            dateAggrType="daily",
            begin=t,
            end=t + 86400000 - 1,
        )
    )
    data = json.loads(
        retrieve("https://www.okx.com/api/v5/public/market-data-history?" + params)
    )
    candidates = [
        r
        for v in data["data"][0]["details"]
        for r in v["groupDetails"]
        if r["filename"] == name
    ]
    if len(candidates) != 1:
        raise ValueError("archive missing " + name)
    item = candidates[0]
    url = item["url"]
    address = urllib.parse.urlparse(url)
    if (
        address.scheme != "https"
        or address.hostname != "static.okx.com"
        or address.path.split("/")[-1] != name
        or float(item["sizeMB"]) > 200
    ):
        raise ValueError("unverified source " + name)
    req = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0 (compatible; PA-history-study/1.0)"}
    )
    with urllib.request.urlopen(req, timeout=60) as res:
        if urllib.parse.urlparse(res.geturl()).hostname != "static.okx.com":
            raise ValueError("unexpected redirect")
        data = res.read(220000001)
        if len(data) > 220000000 or (
            res.headers.get("Content-Length")
            and len(data) != int(res.headers["Content-Length"])
        ):
            raise ValueError("archive size " + name)
        if kind == 1 and not zipfile.is_zipfile(io.BytesIO(data)):
            raise ValueError(name)
        if kind == 4 and data[:2] != b"\x1f\x8b":
            raise ValueError(name)
        with path.open("xb") as f:
            f.write(data)
    return path


def trigger(path, sym, t, d, threshold):
    with zipfile.ZipFile(path) as z:
        if len(z.namelist()) != 1 or z.infolist()[0].file_size > 500000000:
            raise ValueError("trades")
        with z.open(z.namelist()[0]) as stream:
            for r in csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8-sig")):
                stamp = int(r["created_time"])
                if stamp < t:
                    continue
                if stamp >= t + 60000:
                    break
                if r["instrument_name"] != sym + "-USDT-SWAP":
                    raise ValueError("symbol")
                if d * (D(r["price"]) - threshold) >= 0:
                    return stamp, r["price"], r["size"]
    raise ValueError(f"trigger missing {sym} {t}")


def update(book, row):
    if row["action"] == "snapshot":
        for side in book:
            book[side].clear()
    elif row["action"] != "update":
        raise ValueError("action")
    for side in book:
        for change in row[side]:
            price, qty = change[:2]
            if not (0 < float(price) <= 1e15 and 0 <= float(qty) <= 1e15):
                raise ValueError("level")
            if float(qty) == 0:
                book[side].pop(float(price), None)
            else:
                book[side][float(price)] = qty


def execute(book, d, qty, limit):
    if type(d) is not int or d not in (-1, 1) or qty <= 0 or limit <= 0:
        raise ValueError("invalid request")
    if not book["bids"] or not book["asks"] or max(book["bids"]) >= min(book["asks"]):
        raise ValueError("empty or crossed")
    levels = book["asks" if d == 1 else "bids"]
    cost = filled = D(0)
    accepted = D(0)
    for px in sorted(levels, reverse=d < 0):
        size = min(qty - filled, D(levels[px]))
        price = D(str(px))
        cost += size * price
        filled += size
        if d * (price - limit) <= 0:
            accepted += size
        if filled == qty:
            break
    if filled != qty:
        raise ValueError("insufficient book")
    return dict(
        bid=max(book["bids"]),
        ask=min(book["asks"]),
        vwap=float(cost / qty),
        allowed_qty=float(accepted),
        full=int(accepted == qty),
    )


def depth_decision(
    *, decision_ms, trigger_ms, book_ms, expires_ms, quantity, available, complete
):
    """Veto only. A visible quote cannot reserve cash, release a slot or prove a fill."""
    if complete is not True or not all(
        type(v) is int and v > 0 for v in (decision_ms, trigger_ms, book_ms, expires_ms)
    ):
        return "unknown"
    if decision_ms >= expires_ms:
        return "expired"
    if not trigger_ms < book_ms <= decision_ms or decision_ms - book_ms > 250:
        return "stale"
    if not (
        isinstance(quantity, D)
        and isinstance(available, D)
        and quantity.is_finite()
        and available.is_finite()
        and quantity > 0
        and available >= 0
    ):
        return "unknown"
    return "depth_only" if available >= quantity else "insufficient"


def views(path, sym, t, d, qty, limit):
    clocks = [t + i for i in (0, 250, 1000)]
    book = {"bids": {}, "asks": {}}
    known = None
    with tarfile.open(path, mode="r|gz") as ar:
        file = ar.next()
        if not file or not file.isfile() or file.size > 3_000_000_000:
            raise ValueError("bad L2")
        f = ar.extractfile(file)
        for line in f:
            row = json.loads(line)
            if row["instId"] != sym + "-USDT-SWAP":
                raise ValueError("book symbol")
            stamp = int(row["ts"])
            if (known is None and row["action"] != "snapshot") or (
                known is not None and stamp < known
            ):
                raise ValueError("book order")
            while clocks and stamp > clocks[0]:
                when = clocks.pop(0)
                if known is None:
                    raise ValueError("no prior book")
                yield dict(
                    delay_ms=when - t,
                    book_stamp=known,
                    age_ms=when - known,
                    **execute(book, d, qty, limit),
                )
            if not clocks:
                return
            update(book, row)
            known = stamp
    raise ValueError("incomplete depth")


def one(job):
    e, trade, depth = job
    s = e["symbol"]
    d = int(e["side"])
    t = int(e["entry_time"]) * 1000
    actual, price, size = trigger(trade, s, t, d, D(e["trigger"]))
    cap = D(e["bound"])
    base = dict(
        key=e["key"],
        symbol=s,
        trigger=e["trigger"],
        side=d,
        qty=e["qty"],
        bound=e["bound"],
        trade_time=actual,
        trade_price=price,
        trade_size=size,
    )
    rows = []
    for v in views(depth, s, actual, d, D(e["qty"]), cap):
        verdict = depth_decision(
            decision_ms=actual + v["delay_ms"],
            trigger_ms=actual,
            book_ms=v["book_stamp"],
            expires_ms=(int(e["signal"]) + 900) * 1000,
            quantity=D(e["qty"]),
            available=D(str(v["allowed_qty"])),
            complete=True,
        )
        rows.append(dict(base, **v, verdict=verdict))
    return rows


def jobs(folder):
    levels = {r["key"]: r["entry"] for r in loadcsv(folder / "signals_2026_stop.csv")}
    cases = [
        r
        for r in loadcsv(folder / "combined_stop_protected_bounded.csv")
        if float(r["participation"]) > 1
    ]
    for e in cases:
        yield dict(e, trigger=levels[e["key"]], bound=e["entry"])
    for e in loadcsv(folder / "combined_stop_swing_bounded.csv"):
        if int(e["overrun"]):
            from archive import HERE
            from exits import grid

            specs = json.loads((HERE / "products.json").read_text()) | json.loads(
                (HERE / "confirmation.json").read_text()
            )
            trigger0 = levels[e["key"]]
            side = int(e["side"])
            bound = grid(
                float(trigger0) * (1 + side * 0.0005),
                float(specs[e["symbol"]]["tickSz"]),
                -side,
            )
            yield dict(e, trigger=trigger0, bound=str(bound))


def run(folder, cache, dest):
    cache.mkdir(exist_ok=True, parents=True)
    tasks = []
    with ProcessPoolExecutor(3) as pool:
        for e in jobs(folder):
            s = e["symbol"]
            trade, depth = [
                source(
                    s,
                    datetime.fromtimestamp(int(e["entry_time"]), zone)
                    .date()
                    .isoformat(),
                    kind,
                    cache,
                )
                for zone, kind in ((TZ, 1), (timezone.utc, 4))
            ]
            print(s, trade.name, depth.stat().st_size, flush=True)
            tasks.append(pool.submit(one, (e, trade, depth)))
        rows = [r for task in tasks for r in task.result()]
    export(dest, rows)
    print("views", len(rows), "within", sum(r["full"] for r in rows), flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("folder", "cache", "dest"):
        a.add_argument(k, type=Path)
    b = a.parse_args()
    run(b.folder, b.cache, b.dest)
