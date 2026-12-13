"""Build an earlier sample without using future prices to select the entry population."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from admit import evidence
from allocation import money
from archive import LIMITS
from breadth import Context
from compare import export
from entry_sources import START, UNTIL, chunk, digest, frames, verify
from legs_inputs import rates
from liquid_study import limit
from payoff_study import ranking
from regime_study import replay
from second_entry import scan
from verify_minute import require


def votes(data, start=START, until=UNTIL):
    votes = {}
    for s, (b, f, held) in data.items():
        if held:
            continue
        for j in range(18, len(b)):
            stamp = int(b[j, 0])
            if not start <= stamp < until or b[j, 5] <= 0 or b[j - 4, 5] <= 0:
                continue
            h = max(b[j - 18 : j, 2])
            l = min(b[j - 18 : j, 3])
            if h <= l:
                continue
            gap = money(b[j, 4]) * 2 - money(h) - money(l)
            move = b[j, 4] - b[j - 4, 4]
            votes.setdefault(stamp, []).append((gap > 0, gap < 0, move > 0, move < 0))
    return {
        stamp: Context(stamp, "crypto", len(v), *(int(x) for x in np.sum(v, axis=0)))
        for stamp, v in sorted(votes.items())
    }


def prefilter(r, b):
    p = ranking(r, "floor")
    v = evidence(p, b[: b[:, 0].searchsorted(p.end, side="right")], 0, None)
    return v.shallow and v.cost


def candidates(data, spec, period="historic"):
    if period == "bridge":
        from bridge_sources import START as left
        from bridge_sources import UNTIL as right

        ctx = votes(data, left, right)
    else:
        require(period == "historic")
        ctx = votes(data)
    rows = []
    for s, (b, f, held) in data.items():
        for r in scan(b, s, "crypto", spec[s], period):
            c = ctx.get(r["end"])
            r.update(state=c.state() if c else None, cohort=period, reserved=held)
            rows.append(r)
    rows.sort(key=lambda x: (x["end"], x["symbol"]))
    require(len(rows) == len(set(r["key"] for r in rows)))
    chosen = [r for r in rows if prefilter(r, data[r["symbol"]][0])]
    return rows, chosen, ctx


def collect(src, raw, cache, out, local=False, repairs=None, *, bridge=False):
    LIMITS["www.okx.com"] = 0.145
    cache.mkdir(exist_ok=True)
    if bridge:
        from bridge_sources import frames as additional

        data, coverage = additional(src, raw, repairs)
    else:
        data, coverage = frames(src, raw, repairs)
    period = "bridge" if bridge else "historic"
    require(len(data) >= 20 and sum(not held for _, _, held in data.values()) >= 12)
    spec = json.loads((src / "specs.json").read_text())
    rows, chosen, ctx = candidates(data, spec, period)
    print("all, shallow and cost", len(rows), len(chosen), len(ctx), flush=True)
    manifest = {}

    def pages(r):
        s, t = r["symbol"], r["end"]
        p = ranking(r, "floor")
        f = rates(data[s][1], t)
        parts = []
        lo = t - 900
        while lo < t + 74 * 3600:
            hi = min(lo + 300 * 60, t + 74 * 3600)
            file = chunk(cache, s, lo, hi, 60, local, bridge=bridge)
            parts.append(verify(np.load(file), 60, lo, hi, float(spec[s]["ctVal"])))
            manifest[file.name] = digest(file)
            a = np.concatenate(parts)
            r["volume_cap"] = limit(a, t)
            if not r["volume_cap"]:
                return a[:30]
            try:
                end = r["expiry"]
                for mode in ("none", "staged"):
                    e = replay(p, r, spec, set(), a, f, rule="reserve", overlay=mode)
                    if e:
                        end = max(end, e["exit_end"])
                return a[: (end - t + 900) // 60]
            except ValueError as ex:
                if str(ex) != "cannot resolve path " + p.key:
                    raise
            lo = hi
        raise ValueError("unresolved " + p.key)

    slices = {}
    with ThreadPoolExecutor(8) as pool:
        jobs = {pool.submit(pages, r): r for r in chosen}
        for i, future in enumerate(as_completed(jobs)):
            r = jobs[future]
            slices.setdefault(r["symbol"], []).append(future.result())
            if i % 100 == 0:
                print(i, len(jobs), len(manifest), flush=True)
    out.mkdir()
    panels = {}
    prices = {}
    cat = []
    for s, (b, f, held) in data.items():
        key = period + "_" + s
        cat.append(
            dict(
                symbol=s,
                period=period,
                cohort=period,
                market="crypto",
                reserved=held,
            )
        )
        panels[key] = b
        if s in slices:
            z = np.unique(np.concatenate(slices[s]), axis=0)
            require(np.all(np.diff(z[:, 0]) > 0))
            prices[key] = z
            prices[key + "_rates"] = f
    np.savez(out / "frames.npz", **panels)
    np.savez(out / "minutes.npz", **prices)
    export(out / "catalog.csv", cat)
    export(out / "plans.csv", chosen)
    export(
        out / "all.csv",
        [{k: v for k, v in r.items() if k != "volume_cap"} for r in rows],
    )
    export(out / "breadth.csv", [v.export() for v in ctx.values()])
    (out / "specs.json").write_bytes((src / "specs.json").read_bytes())
    repair_hash = (
        json.loads((repairs / "hashes.json").read_text()) if repairs is not None else {}
    )
    (out / "checks.json").write_text(
        json.dumps(
            dict(
                coverage=coverage,
                minutes=manifest,
                raw=json.loads((raw / "hashes.json").read_text()),
                repairs=repair_hash,
            ),
            sort_keys=True,
        )
    )
    print("complete", len(manifest), len(prices), flush=True)


if __name__ == "__main__":
    import sys

    collect(
        *map(Path, sys.argv[1:5]),
        local="--local" in sys.argv,
        bridge="--bridge" in sys.argv,
        repairs=Path(sys.argv[5])
        if len(sys.argv) > 5 and sys.argv[5] != "--local"
        else None,
    )
