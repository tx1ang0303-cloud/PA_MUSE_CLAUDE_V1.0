"""Private cache adapter and portable offline market data with no API calls."""

import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from prepare import universe
from recent_inputs import END, JOIN
from verify_minute import require

TZ = timezone(timedelta(hours=8))


def day(s):
    return int(datetime.fromisoformat(s).replace(tzinfo=TZ).timestamp())


def date(t):
    return datetime.fromtimestamp(t, TZ).isoformat()[:10]


WARM = day("2025-01-01")
START = day("2025-02-01")
CUT = day("2026-01-01")
LAST = END - 86400
RECENT = LAST - 91 * 86400
PROTOCOL = "1c28f17ce72f36a7cc2668efee50b5707600cec1759851dc6399cd92fb6b30c2"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_protocol():
    p = Path(__file__).with_name("trend70_protocol.txt")
    require(
        hashlib.sha256(p.read_text(encoding="utf8").encode()).hexdigest() == PROTOCOL
    )


def check(a, f):
    require(a.ndim == f.ndim == 2 and a.shape[1] == 6 and f.shape[1] == 2)
    t, o, h, l, c, v = a.T
    require(np.isfinite(a).all() and np.isfinite(f).all())
    require((np.diff(t) > 0).all() and (t % 900 == 0).all() and (v >= 0).all())
    require(
        (h >= np.maximum(o, c)).all() and (l <= np.minimum(o, c)).all() and l.min() > 0
    )
    require(t[0] >= WARM and t[-1] == LAST - 900)
    require(f[0, 0] - t[0] <= 28800 and LAST - f[-1, 0] <= 28800 and f[-1, 0] < LAST)
    require(
        (np.diff(f[:, 0]) > 0).all()
        and np.diff(f[:, 0]).max() <= 28800
        and (f[:, 0] % 900 == 0).all()
    )


def build(y25, y26, dec, specfile, dest):
    check_protocol()
    dest.mkdir()
    specs = json.loads(specfile.read_text())
    meta = {}
    for s, (_, m) in sorted(universe().items()):
        require(specs[s]["market"] == m)
        bars = []
        rates = []
        for folder, lo, hi in [(y25, WARM, CUT), (y26, CUT, JOIN), (dec, JOIN, LAST)]:
            p = folder / (s + ".npz")
            if folder == y25 and m == "stock":
                continue
            with np.load(p) as z:
                a, f = z["bars"], z["funding"]
                if folder == dec:
                    a[:, 0] /= 1000
                    f[:, 0] /= 1000
                    require(
                        np.allclose(
                            a[(a[:, 0] >= JOIN - 3600) & (a[:, 0] < JOIN), 1:5],
                            bars[-1][-4:, 1:5],
                        )
                    )
                bars.append(a[(a[:, 0] >= lo) & (a[:, 0] < hi)])
                rates.append(f[(f[:, 0] >= lo) & (f[:, 0] < hi)])
        a = np.vstack(bars)
        f = np.vstack(rates)
        check(a, f)
        path = dest / (s + ".npz")
        np.savez_compressed(path, bars=a, funding=f)
        meta[s] = dict(
            **specs[s],
            sha=digest(path),
            start=date(a[0, 0]),
            bars=len(a),
            funding=len(f),
            missing=int((LAST - a[0, 0]) // 900 - len(a)),
        )
    (dest / "specs.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    print(
        len(meta),
        [sum(x[k] for x in meta.values()) for k in ["bars", "funding", "missing"]],
        date(RECENT),
        date(LAST - 1),
    )


def load(folder):
    check_protocol()
    specs = json.loads((folder / "specs.json").read_text())
    require(set(specs) == set(universe()))
    series = {}
    ranks = {}
    volumes = {}
    for s, x in specs.items():
        require(
            x["market"] == universe()[s][1]
            and all(float(x[k]) > 0 for k in ("ctVal", "lotSz", "minSz", "tickSz"))
        )
        p = folder / (s + ".npz")
        require(digest(p) == x["sha"])
        with np.load(p) as z:
            a, f = z["bars"], z["funding"]
        check(a, f)
        series[s] = (a, f)
        ids = np.flatnonzero((a[:, 0] + 28800) % 86400 == 0)
        ids = ids[ids + 95 < len(a)]
        for i in ids[a[ids + 95, 0] - a[ids, 0] == 85500]:
            v = a[i : i + 96, 5].sum()
            if v > 0:
                volumes.setdefault((int(a[i, 0]) + 86400, x["market"]), []).append(
                    (-v, s)
                )
    for (midnight, _), pool in volumes.items():
        for k, (_, s) in enumerate(sorted(pool), 1):
            ranks[s, midnight] = k
    return series, specs, ranks


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
