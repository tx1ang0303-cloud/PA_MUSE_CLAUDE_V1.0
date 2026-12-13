"""Public closed OKX candles and realized funding only. Preserve each dated input."""

import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode

import numpy as np

from archive import LIMITS, retrieve, utc
from compare import export, loadcsv
from entry_sources import verify
from verify_minute import require


def date(s):
    return utc("2026-" + s) // 1000


LEFT = date("09-01")
SHIFT = date("09-13")
JOIN = date("12-01")
END = date("12-13")
PAD = date("11-27")
RATE = 28800


def rd(p):
    return json.loads(p.read_text())


def dec_rank(p):
    rows = {}
    with np.load(p / "broad/ranking_inputs.npz") as f:
        for k in f.files:
            if not k.startswith("2026_"):
                continue
            a = f[k]
            a = a[(a[:, 0] > date("11-01")) & (a[:, 0] <= JOIN)]
            if len(a) < 100 or a[:, 5].min() <= 0 or not np.all(np.diff(a[:, 6]) == 1):
                continue
            name = "stock" if a[0, 7] else "crypto"
            rows.setdefault(name, []).append(
                (-a[:, 5].sum(), k[5:], len(a), int(a[-1, 0]))
            )
    return [
        {"market": m, "symbol": s, "bars": b, "amount": float(-v), "rank": i, "last": t}
        for m, r in sorted(rows.items())
        for i, (v, s, b, t) in enumerate(sorted(r), 1)
    ]


def universe(p, old):
    orig = {}
    for name in ("inputs", "extra"):
        with np.load(p / name / "frames.npz") as f:
            for k in f.files:
                if k.startswith(("late_", "transfer_")):
                    orig[k.split("_")[1]] = bool(f[k][0, 7])
    require(len(orig) == 105)
    more = dec_rank(p)
    for row in more:
        if row["rank"] <= 40:
            require(row["symbol"] not in orig)
            orig[row["symbol"]] = row["market"] == "stock"
    specs = rd(old / "specs.json")
    for name in ("inputs", "extra"):
        specs.update(rd(p / name / "specs.json"))
    return orig, {s: specs[s] for s in orig}


def fetch(sym, step, lo, hi, spec, raw):
    require(lo < hi <= END and lo >= date("08-01"))
    path = raw / f"{sym}_{step}_{lo}_{hi}.npy"
    if path.exists():
        return np.load(path)
    args = {"instId": sym + "-USDT-SWAP"}
    if step:
        args.update(bar={60: "1m", 1800: "30m", 14400: "4H"}[step], limit=300)
    else:
        args.update(limit=100)
    url = (
        "https://www.okx.com/api/v5/"
        + ("market/history-candles" if step else "public/funding-rate-history")
        + "?"
    )
    rows = []
    cursor = hi
    while cursor > lo:
        args["after"] = int(cursor * 1000)
        obj = json.loads(retrieve(url + urlencode(args)))
        if obj.get("code") != "0" or not obj.get("data"):
            raise ValueError((sym, step, cursor, obj.get("code"), obj.get("msg")))
        a = obj["data"]
        if step:
            page = [(int(r[0]) / 1000, *map(float, r[1:9])) for r in a]
        else:
            require(all(r["instId"] == sym + "-USDT-SWAP" for r in a))
            page = [(int(r["fundingTime"]) / 1000, float(r["realizedRate"])) for r in a]
        require(max(x[0] for x in page) < cursor)
        cursor = min(x[0] for x in page)
        rows.extend(x for x in page if x[0] >= lo)
    a = np.array(sorted(rows), float)
    if step:
        a = verify(a, step, lo, hi, float(spec["ctVal"]))
    else:
        require(
            len(a)
            and np.isfinite(a).all()
            and np.all(np.diff(a[:, 0]) > 0)
            and max(np.diff(np.r_[lo, a[:, 0], hi])) <= 28800
        )
    np.save(path, a)
    return a


def jobs(items, dest, fn):
    LIMITS["www.okx.com"] = 0.255

    def job(item):
        try:
            return fn(item)
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            print("failed", item, repr(exc)[:200], flush=True)
            return None

    with ThreadPoolExecutor(5) as pool:
        r = list(pool.map(job, items))
    print(
        "ready",
        sum(x is not None for x in r),
        "of",
        len(items),
        flush=True,
    )
    require(all(x is not None for x in r))
    return r


def get(p, old, dest):
    dest.mkdir(exist_ok=True)
    syms, specs = universe(p, old)
    path = dest / "dec_rank.csv"
    if not path.exists():
        export(path, dec_rank(p))
    require(loadcsv(path) == [{k: str(v) for k, v in r.items()} for r in dec_rank(p)])
    (dest / "specs.json").write_text(json.dumps(specs, sort_keys=True))
    print("symbols", len(syms), "stocks", sum(syms.values()), flush=True)

    def one(s):
        step = 1800 if syms[s] else 14400
        fetch(s, step, JOIN - 1800 if syms[s] else JOIN - 14400, END, specs[s], dest)
        return s

    jobs(sorted(syms), dest, one)
