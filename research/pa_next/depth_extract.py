"""Point-in-time extracts from OKX trade prints and public L2 snapshots/deltas."""

import argparse
import json
import math
import tarfile
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from compare import loadcsv
from depth_public import archive_name
from verify_minute import require

DELAYS = (50, 250, 1000)


def prints(task):
    folder, s, d, minutes = task
    p = folder / archive_name(s, d, False)
    out = defaultdict(list)
    with zipfile.ZipFile(p) as z:
        require(len(z.infolist()) == 1 and z.infolist()[0].file_size < 4 * 1024**3)
        with z.open(z.namelist()[0]) as f:
            with pd.read_csv(
                f, chunksize=250000, float_precision="round_trip"
            ) as chunks:
                for df in chunks:
                    require((df.instrument_name == s + "-USDT-SWAP").all())
                    sub = df[(df.created_time // 60000 * 60).isin(minutes)]
                    for r in sub.itertuples():
                        t = int(r.created_time)
                        out[t // 60000 * 60].append(
                            [t, int(r.trade_id), float(r.price), float(r.size)]
                        )
    if set(out) != minutes:
        raise ValueError("missing trades " + p.name)
    for a in out.values():
        a.sort()
    return {(s, k): v for k, v in out.items()}


def verify_prints(r, a, ct):
    start = int(r["time"]) * 1000
    require(a and a == sorted(a) and len({t[1] for t in a}) == len(a))
    require(all(start <= t < start + 60000 and 0 < px and 0 < q for t, i, px, q in a))
    px = [x[2] for x in a]
    for key, v in zip(
        ("op", "high", "low", "close"), (px[0], max(px), min(px), px[-1]), strict=True
    ):
        if not math.isclose(v, float(r[key]), rel_tol=1e-10):
            raise ValueError(
                "print price " + r["key"] + " " + key + " " + str(v) + " " + str(r[key])
            )
    total = math.fsum(p * q * ct for t, i, p, q in a)
    if not math.isclose(total, float(r["turnover"]), abs_tol=1e-6, rel_tol=1e-8):
        raise ValueError(
            "print volume " + r["key"] + " " + str(total) + " " + str(r["turnover"])
        )


def trigger(row, ticks, plan):
    d = int(plan["side"])
    how = row["kind"]
    if how == "entry" and row.get("through"):
        px = float(row["through"])
        require(
            row["rule"] in ("return", "early") and d * (float(plan["entry"]) - px) > 0
        )
        for t, i, p, q in ticks:
            if d * (p - px) <= 0:
                return t
        raise ValueError("no traded penetration " + row["key"])
    if how in ("time", "gap_stop", "crossed_guard"):
        return ticks[0][0]
    if how == "entry":
        px = float(row.get("signal_trigger", plan["entry"]))
    else:
        px = float(row["px"])
    side = d if how in ("entry", "first", "target") else -d
    for t, i, p, q in ticks:
        if side * (p - px) >= 0:
            return t
    raise ValueError("no trigger " + row["key"])


class Depth:
    def __init__(self, s):
        self.s = s
        self.at = None
        self.stamp = None
        self.n = 0

    def update(self, r):
        t = int(r["ts"])
        require(
            r["instId"] == self.s + "-USDT-SWAP" and (self.at is None or t >= self.at)
        )
        if r["action"] == "snapshot":
            self.stamp = t
            self.levels = {"asks": {}, "bids": {}}
            self.n = 0
        else:
            require(r["action"] == "update" and self.stamp is not None)
        for name, side in self.levels.items():
            for level in r[name]:
                price, q = float(level[0]), float(level[1])
                # Older 400-row snapshots may pad missing price levels with all zeroes.
                if (
                    price == 0
                    and q == 0
                    and r["action"] == "snapshot"
                    and len(level) == 3
                    and float(level[2]) == 0
                ):
                    continue
                require(math.isfinite(price + q) and price > 0 and q >= 0)
                if q == 0:
                    side.pop(price, None)
                else:
                    side[price] = q
        self.at = t
        self.n += 1

    def view(self, at):
        if self.at is None or self.at >= at or at - self.stamp > 910000:
            raise ValueError("book clock " + self.s + " " + str(at))
        top = {
            k: sorted(a.items(), reverse=k == "bids")[:40]
            for k, a in self.levels.items()
        }
        require(top["bids"] and top["asks"] and top["bids"][0][0] < top["asks"][0][0])
        return dict(
            symbol=self.s,
            at=at,
            last=self.at,
            snapshot=self.stamp,
            changes=self.n,
            **top,
        )


def scan(task):
    folder, s, d, stamps = task
    p = folder / archive_name(s, d, True)
    shots = {}
    book = Depth(s)
    pending = sorted(stamps, reverse=True)
    # Skip entire gzip-decoded blocks until within one snapshot interval.
    with tarfile.open(p, "r:gz") as z:
        member = z.next()
        require(
            member.isfile()
            and member.size < 16 * 1024**3
            and member.name.startswith(s + "-USDT-SWAP-")
        )
        with z.extractfile(member) as f:
            rest = b""
            while pending:
                block = f.read(1024 * 1024)
                if not block:
                    break
                chunk = rest + block
                pos = chunk.rfind(b"\n")
                if pos < 0:
                    rest = chunk
                    continue
                rest = chunk[pos + 1 :]
                chunk = chunk[: pos + 1]
                tail = chunk.rfind(b'"ts":"')
                require(tail >= 0)
                if int(chunk[tail + 6 : tail + 19]) < pending[-1] - 910000:
                    continue
                for line in chunk.splitlines():
                    pos = line.find(b'"ts":"')
                    require(pos >= 0)
                    ts = int(line[pos + 6 : pos + 19])
                    if ts < pending[-1] - 910000:
                        continue
                    while pending and ts >= pending[-1]:
                        when = pending.pop()
                        shots[s, when] = book.view(when)
                    if not pending:
                        break
                    if ts < pending[-1] - 910000:
                        continue
                    if b'"action":"snapshot"' in line or book.stamp is not None:
                        book.update(json.loads(line))
            if pending and rest:
                r = json.loads(rest)
                if int(r["ts"]) < pending[-1]:
                    book.update(r)
            for t in pending:
                shots[s, t] = book.view(t)
    return shots


def run(sample, prev, folder, out, jobs):
    out.mkdir(exist_ok=True)
    rows = loadcsv(sample)
    direct = (prev / "plans.csv").is_file()
    plans = {
        r["key"]: r
        for r in loadcsv(prev / ("plans.csv" if direct else "inputs21/universe.csv"))
    }
    meta = json.loads(
        (prev / ("specs.json" if direct else "inputs21/specs.json")).read_text()
    )
    trades = defaultdict(set)
    for r in rows:
        trades[r["symbol"], r["trades_day"]].add(int(r["time"]))
    ticks = {}
    books = defaultdict(set)
    with ProcessPoolExecutor(jobs) as pool:
        for result in pool.map(
            prints, [(folder, s, d, a) for (s, d), a in trades.items()]
        ):
            ticks.update(result)
        records = []
        for r in rows:
            s = r["symbol"]
            t = int(r["time"])
            a = ticks[s, t]
            verify_prints(r, a, float(meta[s]["ctVal"]))
            when = trigger(r, a, plans[r["key"]])
            books[s, r["book_day"]].update(when + lag for lag in DELAYS)
            records.append(dict(row=r, ticks=a, trigger=when))
        print("trade minutes", len(ticks), "ready", len(records), flush=True)
        (out / "prints.json").write_text(json.dumps(records, allow_nan=False))
        shots = {}
        tasks = []
        for (s, d), times in books.items():
            local = out / (s + "_" + d + ".json")
            if not local.exists():
                tasks.append((folder, s, d, times))
        errors = []
        for job, future in [(job, pool.submit(scan, job)) for job in tasks]:
            _, s, d, times = job
            try:
                result = future.result()
                (out / (s + "_" + d + ".json")).write_text(
                    json.dumps([v for k, v in result.items()], allow_nan=False)
                )
            except Exception as ex:
                errors.append((s, d, str(ex)))
                print(errors[-1], flush=True)
        if errors:
            raise ValueError("missing books " + str(len(errors)))
        for (s, d), times in books.items():
            batch = json.loads((out / (s + "_" + d + ".json")).read_text())
            require({r["at"] for r in batch} == times)
            shots.update({(s, v["at"]): v for v in batch})
    for rec in records:
        rec["shots"] = [
            shots[rec["row"]["symbol"], rec["trigger"] + lag] for lag in DELAYS
        ]
    (out / "depth.json").write_text(
        json.dumps(records, allow_nan=False, separators=(",", ":"))
    )
    print("book dates", len(books), "points", len(shots))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("sample", "prev", "folder", "out"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--jobs", type=int, default=5)
    a = cli.parse_args()
    run(a.sample, a.prev, a.folder, a.out, a.jobs)
