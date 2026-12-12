"""Complete the missing 74 calendar days from archived OKX minute / funding tapes."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from archive import HERE, utc
from breadth import contexts
from channel import period
from compare import export, loadcsv
from edge_inputs import window
from liquid_study import limit
from payoff_study import ranking
from second_entry import COLUMNS, scan
from verify_minute import require

PROTOCOL = json.loads((HERE / "chain_protocol.json").read_text())
START = utc(PROTOCOL["from"]) // 1000
END = utc(max(PROTOCOL["until"].values())) // 1000


def clip(folders, y, s, field, lo, hi):
    pieces = []
    for yr in (y - 1, y, y + 1):
        if (str(yr), s) not in folders:
            continue
        folder = folders[str(yr), s]
        if field == "minutes":
            a = np.load(folder / (s + ".npy"), mmap_mode="r")
        else:
            with np.load(folder / (s + ".npz")) as z:
                a = z[field]
        i, j = a[:, 0].searchsorted([lo, hi])
        if i < j:
            pieces.append(a[i:j])
    data = np.concatenate(pieces)
    step = {"minutes": 60, "bars": 900, "funding": 28800}[field]
    require(np.all(np.diff(data[:, 0]) > 0) and np.all(np.diff(data[:, 0]) <= step))
    return data


def build(prior, folders, out):
    out.mkdir()
    specs = json.loads((prior / "specs.json").read_text())
    rows = [r for r in loadcsv(prior / "plans.csv") if int(r["end"]) >= START]
    catalog = [
        r
        for r in loadcsv(prior / "catalog.csv")
        if r["period"] in {"july", "2024", "2025", "2026", "recent"}
    ]
    keep = {r["period"] + "_" + r["symbol"] for r in catalog}
    with np.load(prior / "frames.npz") as f:
        frames = {k: f[k] for k in keep}
    with np.load(prior / "minutes.npz") as f:
        minutes = {k: f[k] for k in f if k.removesuffix("_rates") in keep}
    stamps = {
        (int(r["stamp"]), r["market"]): r
        for r in loadcsv(prior / "breadth.csv")
        if int(r["stamp"]) >= START
    }
    for tag, (begin, until) in PROTOCOL["bridges"].items():
        y = int(begin[:4])
        lo, hi = utc(begin) // 1000, utc(until) // 1000
        block = [
            dict(r, period=tag)
            for r in catalog
            if r["period"] == str(y) and int(specs[r["symbol"]]["listTime"]) < hi * 1000
        ]
        require(block and all(r["market"] == "crypto" for r in block))
        require(not any(lo <= int(r["end"]) < hi for r in rows))
        for k in list(stamps):
            if lo <= k[0] < hi:
                del stamps[k]
        bars = {
            r["symbol"]: clip(folders, y, r["symbol"], "bars", lo - 28 * 86400, hi)
            for r in block
        }
        ctx = contexts(
            (
                (s, "crypto", bool(int(r["reserved"])), bars[s])
                for r in block
                for s in [r["symbol"]]
            ),
            start=lo,
            stop=hi,
        )
        stamps.update({k: c.export() for k, c in ctx.items()})
        for r in block:
            s = r["symbol"]
            name = tag + "_" + s
            b = period(bars[s], False)[COLUMNS].to_numpy(dtype=float)
            frames[name] = b
            a = clip(folders, y, s, "minutes", lo - 900, hi + 74 * 3600)
            require(
                a[-1, 0] == hi + 74 * 3600 - 60
                and a[0, 0] <= max(lo, int(specs[s]["listTime"]) // 1000) + 60
            )
            mask = np.zeros(len(a), bool)
            for plan in scan(b, s, "crypto", specs[s], tag):
                t = plan["end"]
                cap = limit(a, t)
                c = ctx.get((t, "crypto"))
                plan.update(
                    reserved=r["reserved"],
                    cohort=r["cohort"],
                    state=c.state() if c else None,
                    volume_cap=cap,
                )
                i, j = window(a, ranking(plan, "floor"), cap)
                mask[i:j] = True
                rows.append(plan)
            if mask.any():
                minutes[name] = a[mask]
                minutes[name + "_rates"] = clip(
                    folders, y, s, "funding", lo - 28800, hi + 74 * 3600
                )
        catalog.extend(block)
        print(tag, len(block), flush=True)
    rows.sort(key=lambda r: (int(r["end"]), r["symbol"]))
    require(
        len(rows)
        == len({(r["symbol"], int(r["end"])) for r in rows})
        == len({r["key"] for r in rows})
    )
    export(out / "plans.csv", rows)
    export(out / "catalog.csv", catalog)
    export(out / "breadth.csv", [stamps[k] for k in sorted(stamps)])
    (out / "specs.json").write_bytes((prior / "specs.json").read_bytes())
    np.savez(out / "frames.npz", **{k: frames[k] for k in sorted(frames)})
    np.savez(out / "minutes.npz", **minutes)
    print(len(rows), Counter(r["period"] for r in rows))


if __name__ == "__main__":
    import sys

    prior, manifest, out = map(Path, sys.argv[1:])
    folders = {
        (y, s): Path(folder) for y, s, folder in json.loads(manifest.read_text())
    }
    build(prior, folders, out)
