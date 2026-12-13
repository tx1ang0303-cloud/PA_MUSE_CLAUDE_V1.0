"""Extra PA39 symbols. Only local PA34 inputs and the PA38 ranking are used for selection."""

import json
import sys
from pathlib import Path

import numpy as np

from archive import utc
from compare import export, loadcsv
from entry_sources import digest
from retest_minutes import compact
from session_setup import signals
from session_source import obtain
from verify_minute import require


def allowed(row):
    t = int(row["end"])
    date = lambda x: utc(x) // 1000
    if row["period"] == "past":
        return t >= date("2022-08-08") and (
            t + 74 * 3600 <= date("2022-12-18") or t >= date("2022-12-20")
        )
    if row["period"] == "late":
        return t >= date("2026-06-01" if row["market"] == "stock" else "2024-08-08")
    return row["period"] == "middle"


def make(base, src, target):
    target.mkdir()
    old = json.loads((src / "specs.json").read_text())
    meta = json.loads((base / "inputs/specs.json").read_text())
    stocks = sorted(
        r["symbol"]
        for r in loadcsv(src / "rank.csv")
        if r["market"] == "stock" and r["taken"] == "0"
    )
    with np.load(base / "earlier/frames.npz") as z:
        coins = sorted(
            k[9:] for k in z.files if k.startswith("historic_") and k[9:] not in old
        )
    require(
        len(coins) == 33 and len(stocks) == 17 and not set(old) & set(coins + stocks)
    )
    history = {}
    rates = {}
    hashes = {}
    for period, folder, tags in [
        ("past", "earlier", ["historic"]),
        ("middle", "bridge", ["bridge"]),
        ("late", "inputs", ["2024", "2025", "2026"]),
    ]:
        path = base / folder
        for name in ["frames.npz", "minutes.npz"]:
            hashes[folder + "/" + name] = digest(path / name)
        with np.load(path / "frames.npz") as f, np.load(path / "minutes.npz") as g:
            for s in coins + (stocks if period == "late" else []):
                key = period + "_" + s
                keys = [tag + "_" + s for tag in (tags if s in coins else ["2026"])]
                x = np.concatenate([f[k] for k in keys])
                y = np.concatenate([g[k + "_rates"] for k in keys])
                require(np.isfinite(y).all() and np.all(np.diff(y[:, 0]) > 0))
                history[key] = x
                rates[key + "_rates"] = y
    (target / "origins.json").write_text(json.dumps(hashes, sort_keys=True))
    (target / "specs.json").write_text(
        json.dumps({s: meta[s] for s in stocks + coins}, sort_keys=True)
    )
    np.savez_compressed(target / "frames.npz", **history)
    np.savez_compressed(target / "rates.npz", **rates)
    rows = signals(target)
    for row in rows:
        row["coverage"] = int(allowed(row))
    export(target / "signals.csv", rows)
    print("candidates", len(rows), sum(r["coverage"] for r in rows), flush=True)


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    items = list(map(Path, args))
    if cmd == "make":
        make(*items)
    elif cmd == "get":
        obtain(*items)
    elif cmd == "read":
        compact(
            *items,
            symbols=sorted(
                {
                    r["symbol"]
                    for r in loadcsv(items[0] / "signals.csv")
                    if int(r["coverage"])
                }
            ),
        )
    else:
        raise ValueError(cmd)
