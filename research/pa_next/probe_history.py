"""Freeze earlier confirmed minutes without bridging missing market or funding history."""

import json
import shutil
import sys
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np

from archive import TZ
from compare import loadcsv
from opening_paths import prepare_rows
from opening_range import examine
from prepare import aggregate
from probe_archive import BOUND, LEFT, previous_sessions
from verify_minute import require


def ym(t):
    return datetime.fromtimestamp(t, TZ).strftime("%Y-%m")


def make_rows(src, *, first=(2023, 9, 1), left=LEFT, bounds=BOUND):
    meta = json.loads((src / "specs.json").read_text())
    with np.load(src / "sessions.npz") as group:
        bars = {s: group[s] for s in sorted(meta)}
    history = {s: deque(maxlen=10) for s in meta}
    rows, stats = [], []
    for t, close in previous_sessions(first):
        now = {}
        for s, a in bars.items():
            m = a[slice(*a[:, 0].searchsorted([t, close]))]
            if len(m):
                require(np.array_equal(m[:, 0], np.arange(t, close, 900)))
                now[s] = m
        if t >= left:
            leaders = sorted(
                (-sum(x[0] for x in v), s) for s, v in history.items() if len(v) == 10
            )
            month_end = next(j for j in bounds if j > t)
            for rank, (vol, s) in enumerate(leaders[:24], 1):
                typical = median(x[1] for x in history[s])
                reason = "missing_today"
                if s in now:
                    reason, record = examine(
                        s,
                        "crypto",
                        float(meta[s]["tickSz"]),
                        t,
                        close - 900,
                        now[s][:-1],
                        typical,
                        rank,
                        owner="system",
                    )
                    if record:
                        if record["end"] + 72 * 3600 + 60 > month_end:
                            reason = "month_edge"
                        else:
                            rows.append(record)
                stats.append(
                    {
                        "session": t,
                        "market": "crypto",
                        "symbol": s,
                        "rank": rank,
                        "prior": -vol,
                        "normal": typical,
                        "status": reason,
                    }
                )
        for s, hist in history.items():
            if (
                s not in now
                or sum(now[s][:, 5]) <= 0
                or now[s][:, 2].max() <= now[s][:, 3].min()
            ):
                hist.clear()
            else:
                m = now[s]
                hist.append(
                    (
                        float(m[:, 5].sum()),
                        float((m[:, 2].max() - m[:, 3].min()) / m[0, 1]),
                    )
                )
    return sorted(rows, key=lambda r: (r["end"], r["symbol"])), stats


def freeze(src, dest, *, first=(2023, 9, 1), left=LEFT, bounds=BOUND, history=900):
    dest.mkdir()
    shutil.copyfile(src / "eligible.json", dest / "specs.json")
    shutil.copyfile(src / "provenance.csv", dest / "provenance.csv")
    days = list(previous_sessions(first))
    groups = defaultdict(list)
    for r in loadcsv(src / "provenance.csv"):
        if r["status"] in ("ok", "aligned"):
            groups[r["symbol"]].append(r["month"])
    quotes = {}
    funding = {}
    offsets = {}
    for s, months in sorted(groups.items()):
        dates = []
        cost = []
        lags = []
        for month in sorted(months):
            f = src / (s + "_" + month)
            raw = np.load(str(f) + ".npy", mmap_mode="r")
            paid = np.load(str(f) + "_fees.npy")
            stamps = Path(str(f) + "_offsets.npy")
            lag = np.load(stamps) if stamps.exists() else np.zeros(len(paid))
            require(len(paid) == len(lag) and np.all((lag >= 0) & (lag < 60)))
            cost.append(paid)
            lags.append(lag)
            for start, end in days:
                if ym(start) != month:
                    continue
                index = int((start - raw[0, 0]) / 60)
                block = raw[index : index + (end - start) // 60]
                if ym(end - 60) != month:
                    following = ym(end - 60)
                    if following not in months:
                        continue
                    extra = np.load(src / (s + "_" + following + ".npy"), mmap_mode="r")
                    block = np.concatenate(
                        (block, extra[: (end - start) // 60 - len(block)])
                    )
                require(np.array_equal(block[:, 0], np.arange(start, end, 60)))
                dates.append(aggregate(block.reshape(-1, 15, 6)))
        quotes[s] = np.concatenate(dates)
        funding[s] = np.concatenate(cost)
        offsets[s] = np.column_stack((funding[s][:, 0], np.concatenate(lags)))
    np.savez_compressed(dest / "sessions.npz", **quotes)
    np.savez_compressed(dest / "offsets.npz", **offsets)
    rows, stats = make_rows(dest, first=first, left=left, bounds=bounds)
    data = {}
    for s in sorted(quotes):
        blocks = []
        last = 0
        for x in rows:
            if x["symbol"] != s:
                continue
            t = x["end"]
            a = max(last, t - history)
            b = t + 72 * 3600 + 60
            if b <= a:
                continue
            raw = np.load(src / (s + "_" + ym(t) + ".npy"), mmap_mode="r")
            i = int((a - raw[0, 0]) / 60)
            require(i >= 0)
            block = raw[i : i + (b - a) // 60]
            require(np.array_equal(block[:, 0], np.arange(a, b, 60)))
            blocks.append(block.copy())
            last = b
        if blocks:
            data["range_" + s] = np.concatenate(blocks)
            data["range_" + s + "_rates"] = funding[s]
    np.savez_compressed(dest / "minutes.npz", **data)
    print("early", len(rows), len(stats), len(quotes), flush=True)


def create(src, dest):
    dest.mkdir()
    rows, stats = make_rows(src)
    prepare_rows(src, dest, rows, stats)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("freeze", "create"):
        raise SystemExit("probe_history.py freeze MONTHS EARLY | create EARLY PRIOR")
    (freeze if sys.argv[1] == "freeze" else create)(*map(Path, sys.argv[2:]))
