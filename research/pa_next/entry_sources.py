"""Bounded public OKX data. Read-only market pages and monthly funding archives."""

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from archive import HERE, LIMITS, fetch_one, inventory, retrieve, utc
from compare import loadcsv
from edge_archive import read_month
from verify_minute import require

PROTOCOL = json.loads((HERE / "entry_protocol.json").read_text())
BEGIN = utc("2022-04-01") // 1000
START, UNTIL = (utc(k) // 1000 for k in PROTOCOL["new"])
END = utc(PROTOCOL["cut"]) // 1000
STEPS = {14400: "4H", 60: "1m"}


def population(src):
    spec = json.loads((src / "specs.json").read_text())
    anchor = {
        r["symbol"]: r["reserved"]
        for r in loadcsv(src / "catalog.csv")
        if r["period"] == "2024"
    }
    names = json.loads((HERE / "edge_universe.json").read_text())
    syms = {
        s: (float(spec[s]["ctVal"]), int(anchor[s]))
        for s in names
        if int(spec[s]["listTime"]) <= BEGIN * 1000
    }
    require(len(syms) == 65)
    return syms


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(a, step, lo, hi, face):
    if not (
        a.shape == ((hi - lo) // step, 9)
        and np.isfinite(a).all()
        and np.array_equal(a[:, 0], np.arange(lo, hi, step))
    ):
        raise ValueError("coverage")
    t, o, h, l, c, v, base, quote, confirmed = a.T
    if not (
        np.all(confirmed == 1)
        and np.all(
            (l > 0)
            & (l <= np.minimum(o, c))
            & (np.maximum(o, c) <= h)
            & (v >= 0)
            & (quote >= 0)
            & ((quote > 0) == (v > 0))
        )
    ):
        raise ValueError("ohlcv")
    if not np.allclose(v * face, base, rtol=1e-7, atol=1e-12):
        raise ValueError("face")
    if not np.all(
        (quote >= l * base * (1 - 1e-5) - 1e-6)
        & (quote <= h * base * (1 + 1e-5) + 1e-6)
    ):
        raise ValueError("turnover")
    return a[:, [0, 1, 2, 3, 4, 7]].copy()


def fetch(s, lo, hi, step, *, bridge=False):
    start, end = (
        (utc("2023-06-24") // 1000, utc("2024-07-01") // 1000)
        if bridge
        else (BEGIN, END)
    )
    require(
        s in json.loads((HERE / "edge_universe.json").read_text())
        and start <= lo < hi <= end
        and step in STEPS
        and lo % step == hi % step == 0
    )
    cursor = hi
    rows = []
    while cursor > lo:
        args = dict(
            instId=s + "-USDT-SWAP",
            bar=STEPS[step],
            limit=min(300, (cursor - lo) // step),
            after=cursor * 1000,
        )
        url = "https://www.okx.com/api/v5/market/history-candles?" + urlencode(args)
        for attempt in range(4):
            response = json.loads(retrieve(url))
            if response.get("code") == "0":
                break
            time.sleep(2**attempt)
        if response.get("code") != "0":
            raise OSError("market limit")
        z = response["data"]
        if not z:
            break
        require(all(int(r[0]) % 1000 == 0 for r in z))
        block = [(int(r[0]) // 1000, *map(float, r[1:])) for r in z]
        require(max(v[0] for v in block) < cursor)
        cursor = min(v[0] for v in block)
        rows.extend(v for v in block if v[0] >= lo)
    return np.array(sorted(rows), float).reshape(-1, 9)


def chunk(folder, s, lo, hi, step, local, *, bridge=False):
    path = folder / f"{s}_{step}_{lo}_{hi}.npy"
    if not local and not path.exists():
        data = fetch(s, lo, hi, step, bridge=bridge)
        with path.open("xb") as f:
            np.save(f, data, allow_pickle=False)
    return path


def collect(src, folder, local=False):
    folder.mkdir(exist_ok=True)
    syms = population(src)
    symbols = sorted(syms)
    LIMITS["www.okx.com"] = 0.145
    manifest = folder / "index.json"
    if not local and not manifest.exists():
        links = {}
        for a, b in [
            ("2022-04-01", "2022-09-01"),
            ("2022-09-01", "2023-02-01"),
            ("2023-02-01", "2023-07-01"),
        ]:
            for i in range(0, len(symbols), 5):
                links.update(inventory(symbols[i : i + 5], a, b, 3))
        manifest.write_text(json.dumps(links, indent=1))
    links = json.loads(manifest.read_text())
    print("files", len(links), flush=True)

    def fees(s):
        out = {}
        for name, url in sorted(links.items()):
            if name.startswith(s + "-"):
                file = folder / name
                if local:
                    h = digest(file)
                else:
                    _, h = fetch_one(folder, (name, url))
                if len(h) != 64:
                    raise OSError("funding download " + name)
                out[name] = h
        return out

    def bars(s):
        file = chunk(folder, s, BEGIN, END, 14400, local)
        return {file.name: digest(file)}

    hashes = {}
    with ThreadPoolExecutor(6) as io, ThreadPoolExecutor(6) as net:
        jobs = [p.submit(op, s) for s in symbols for p, op in ((io, bars), (net, fees))]
        for i, j in enumerate(as_completed(jobs)):
            hashes.update(j.result())
            if i % 20 == 0:
                print(i, len(hashes), flush=True)
    if local:
        require(hashes == json.loads((folder / "hashes.json").read_text()))
    else:
        (folder / "hashes.json").write_text(json.dumps(hashes, sort_keys=True))


def frames(src, folder, repairs=None):
    hashes = json.loads((folder / "hashes.json").read_text())
    if repairs is not None:
        from entry_repair import fix, invalid

        repair_hash = json.loads((repairs / "hashes.json").read_text())
    data = {}
    info = []
    for s, (unit, held) in population(src).items():
        bar = chunk(folder, s, BEGIN, END, 14400, True)
        require(hashes[bar.name] == digest(bar))
        try:
            a = np.load(bar)
            count = 0
            if repairs is not None:
                count = len(invalid(a))
                a = fix(s, a, repairs, unit, repair_hash)
            z = verify(a, 14400, BEGIN, END, unit)
            keys = sorted(
                k for k in hashes if k.startswith(s + "-") and "-fundingrates-" in k
            )
            if len(keys) != 15:
                raise ValueError("funding months")
            f = np.concatenate(
                [
                    read_month(
                        folder / k, hashes[k], s, "fundingrates", delayed_december=True
                    )
                    for k in keys
                ]
            )
            if not np.array_equal(
                f[:, 0] // 28800, np.arange(BEGIN, END, 28800) // 28800
            ):
                raise ValueError("funding continuity")
            z[:, 0] += 14400
            frame = np.column_stack([z, z[:, 0] // 14400 - 1, np.zeros(len(z))])
            data[s] = (frame, f, held)
            info.append(
                dict(
                    symbol=s,
                    bars=len(z),
                    fees=len(f),
                    reserved=held,
                    corrected=count,
                    delayed=int((f[:, 0] % 3600 != 0).sum()),
                )
            )
        except ValueError as ex:
            info.append(dict(symbol=s, excluded=str(ex)))
    return data, info


if __name__ == "__main__":
    import sys

    src, folder = map(Path, sys.argv[1:3])
    collect(src, folder, "--local" in sys.argv)
    data, info = frames(src, folder)
    print("valid", len(data), "excluded", [r for r in info if "excluded" in r])
