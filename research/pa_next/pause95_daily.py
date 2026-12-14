"""Reconcile incomplete monthly bars against independently checksummed daily files."""

import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np

from compare import export
from trend91_fetch import ROOT, fetch
from verify_minute import require

SYMBOLS = ["GRT", "HBAR", "IOTA", "KSM", "MANA", "RSR", "SAND", "YFI", "ZEC", "ZIL"]
DATES = [
    "2022-02-25",
    "2022-02-26",
    "2022-02-27",
    "2022-02-28",
    "2022-04-01",
    "2022-04-02",
    "2022-04-03",
]


def files():
    for s in SYMBOLS:
        for d in DATES:
            pair = s + "USDT"
            n = pair + "-15m-" + d + ".zip"
            yield (
                s,
                d,
                n,
                ROOT.replace("monthly", "daily") + "klines/" + pair + "/15m/" + n,
            )


def get(folder):
    folder.mkdir(exist_ok=True)
    with ThreadPoolExecutor(6) as p:
        print(sum(p.map(lambda v: fetch(folder, v), files())), flush=True)


def supplement(folder, dest):
    output = {}
    manifest = []
    for s, d, name, url in files():
        b = (folder / name).read_bytes()
        h, n = (folder / (name + ".CHECKSUM")).read_text(encoding="ascii").split()
        require(n == name and sha256(b).hexdigest() == h)
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            require(
                z.namelist() == [name[:-3] + "csv"]
                and z.infolist()[0].file_size < 300000
            )
            raw = z.read(z.namelist()[0])
        x = np.loadtxt(
            io.BytesIO(raw), delimiter=",", skiprows=int(not raw[:1].isdigit())
        )
        t = (date.fromisoformat(d) - date(1970, 1, 1)).days * 86400000
        require(
            x.shape == (96, 12) and np.array_equal(x[:, 0], t + np.arange(96) * 900000)
        )
        manifest.append({"s": s, "day": d, "url": url, "sha256": h})
        output[s, d] = x
    export(dest / "days.csv", manifest)
    return output


def patch(daily, s, month, x):
    if s not in SYMBOLS or month not in ("2022-02", "2022-04"):
        return x
    seq = [daily[s, d] for d in DATES if d.startswith(month)]
    if month == "2022-02":
        require(np.array_equal(x[-96:], seq[0]))
        return np.vstack([x, *seq[1:]])
    require(np.array_equal(x[:96], seq[-1]))
    return np.vstack([*seq[:-1], x])


def repair(folder, row, daily):
    from boost92_data import decode

    s, month, kind, name, url = row
    b = (folder / name).read_bytes()
    h, n = (folder / (name + ".CHECKSUM")).read_text(encoding="ascii").split()
    require(name == n and h == sha256(b).hexdigest() and kind == "k")
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        require(
            z.namelist() == [name[:-3] + "csv"] and z.infolist()[0].file_size < 3000000
        )
        buf = z.read(z.namelist()[0])
    raw = np.loadtxt(
        io.BytesIO(buf), delimiter=",", skiprows=int(not buf[:1].isdigit())
    )
    full = patch(daily, s, month, raw)
    # Re-run the monthly decoder after reconciling identical overlap days.
    dst = io.BytesIO()
    np.savetxt(dst, full, delimiter=",", fmt="%.17g")
    arr, ms = decode(dst.getvalue(), kind, month, s, {})
    return arr, {
        "s": s,
        "month": month,
        "kind": kind,
        "url": url,
        "sha256": h,
        "rows": len(arr),
        "max_ms": ms,
    }


if __name__ == "__main__":
    get(Path(sys.argv[1]))
