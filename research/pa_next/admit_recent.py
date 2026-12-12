"""Build December public-data test windows. Data scope decided before replay."""

import argparse
import json
from pathlib import Path

import numpy as np

from admit_fetch import collect, file
from channel import period
from december import CUT, END, JOIN, START, validate
from legs_inputs import bars
from prepare import compress
from regime_study import layout
from second_entry import COLUMNS, scan
from verify_minute import require
from window_inputs import calendar


def intervals(b, market, s, spec):
    frame = period(b, market == "stock")[COLUMNS].to_numpy(dtype=float)
    return list(scan(frame, s, market, spec, "recent"))


def combine(folder, s, market, dest):
    start = START - 14 * 86400
    history = bars(folder, s)
    old = history[history[:, 0] >= start]
    require(old[-1, 0] + 900 == JOIN)
    ext = np.load(file(dest, s, 900, JOIN - 86400, CUT))
    validate(ext, 900, JOIN - 86400, CUT)
    if market == "stock":
        last = np.load(file(dest, s, 900, CUT, END))
        validate(last, 900, CUT, END)
        ext = np.vstack((ext, last))
    overlap = old[old[:, 0] >= JOIN - 86400]
    sample = ext[ext[:, 0] < JOIN]
    require(np.array_equal(overlap[:, 0], sample[:, 0]))
    active = overlap[:, 5] > 0
    if not np.allclose(
        overlap[active, 1:5], sample[active, 1:5], rtol=1e-10, atol=1e-14
    ):
        raise ValueError("overlap " + s)
    return np.vstack((old, ext[ext[:, 0] >= JOIN]))


def ranges(z, plan):
    t = plan["end"]
    end = plan["exit_by"] or t + 72 * 3600
    if t + 900 <= JOIN and end + 60 <= JOIN:
        return
    bar = z[z[:, 0].searchsorted(t)]
    require(bar[0] == t)
    touch = bar[5] > 0 and (
        bar[2] >= plan["entry"] if plan["side"] == 1 else bar[3] <= plan["entry"]
    )
    start = max(JOIN, t - 900)
    stop = min(END, end + 3600) if touch else t + 900
    if start < stop:
        yield start, stop


def join(quotes):
    merged = []
    for a, b in sorted(quotes):
        if not merged or merged[-1][1] < a:
            merged.append([a, b])
        else:
            merged[-1][1] = max(b, merged[-1][1])
    return merged


def funding_end(dest, s, blocks):
    # Previously validated full coverage is also sufficient for a shorter path.
    return (
        END
        if file(dest, s, 0, JOIN, END).exists()
        else max(JOIN + 28800, blocks[-1][1])
    )


def build(specs, items, dest, out):
    out.mkdir(exist_ok=True)
    requests = []
    series = {}
    local = {}
    for year, s, m, held, c, folder in items:
        if year != 2026:
            continue
        b = combine(folder, s, m, dest)
        signals = intervals(b, m, s, specs[s])
        blocks = join([span for r in signals for span in ranges(b, r)])
        series[s] = (b, signals, blocks, m)
        local[s] = folder
        if blocks:
            requests.extend((s, 60, a, z) for a, z in blocks)
            requests.append((s, 0, JOIN, funding_end(dest, s, blocks)))
    print(
        "instruments",
        len(series),
        "plans",
        sum(len(r) for _, r, *_ in series.values()),
        "requests",
        len(requests),
        flush=True,
    )
    collect(dest, requests, specs, "trades.txt")
    checks = []
    for s, (b, signals, blocks, m) in series.items():
        d = local[s]
        with np.load(d / (s + ".npz")) as z:
            f = z["funding"]
        f = f[(f[:, 0] >= START - 28800) & (f[:, 0] < JOIN)]
        raw = np.load(d / (s + ".npy"), mmap_mode="r")
        old = raw[raw[:, 0].searchsorted(START - 900) :]
        require(old[-1, 0] + 60 == JOIN)
        chunks = [old]
        if blocks:
            until = funding_end(dest, s, blocks)
            ext = np.load(file(dest, s, 0, JOIN, until))
            ext = ext[ext[:, 0] < blocks[-1][1]]
            f = np.vstack([f, ext])
            validate(f, 0, START - 28800, blocks[-1][1])
            for lo, hi in blocks:
                part = np.load(file(dest, s, 60, lo, hi))
                validate(part, 60, lo, hi)
                chunks.append(part)
                z = compress(part)
                known = z[(z[:, 0] < b[-1, 0] + 900) & (z[:, 5] > 0)]
                matching = b[b[:, 0].searchsorted(known[:, 0])]
                if not np.allclose(
                    known[:, :5], matching[:, :5], rtol=1e-10, atol=1e-14
                ):
                    raise ValueError("bar mismatch " + s)
        a = np.vstack(chunks)
        require((np.diff(a[:, 0]) > 0).all())
        np.save(out / (s + ".npy"), a)
        np.savez(out / (s + ".npz"), funding=f, bars=b)
        checks.append(
            dict(
                symbol=s,
                market=m,
                bars=len(b),
                signals=len(signals),
                minute_windows=blocks,
                api_minutes=len(a) - len(old),
                fees=len(f),
            )
        )
    (out / "checks.json").write_text(json.dumps(checks, indent=1))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for k in ("config", "e", "f", "g", "h", "extra", "dest", "out"):
        cli.add_argument(k, type=Path)
    a = cli.parse_args()
    build(*calendar(layout(a.config), a.e, a.f, a.g, a.h, a.extra), a.dest, a.out)
