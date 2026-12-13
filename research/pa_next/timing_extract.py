"""Prepare public minute windows outside the reproducibility bundle. No account access."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from archive import LIMITS
from chain_inputs import clip
from december import fetch, validate
from entry_sources import chunk, verify
from legs_inputs import rates
from regime_study import replay
from timing_inputs import choose
from verify_minute import require


def gather(src, bank, folders, cache, out, *, offline=False, follow=False):
    LIMITS["www.okx.com"] = 0.165
    if follow:
        from follow_inputs import choose as deferred

        _, _, extra = deferred(src, bank)
    else:
        _, _, extra = choose(src, bank)
    spec = json.loads((src / "specs.json").read_text())
    cache.mkdir(exist_ok=True)
    paths = {}

    def item(task):
        p, y, qs, r, f = task
        s = p.symbol
        t = p.end
        lo = t - 900
        deadline = min((p.exit_by or t + 72 * 3600) + 3600, t + 74 * 3600)

        def length(a):
            last = p.expiry
            for trial in qs:
                q, arm = trial if follow else (trial, None)
                event = replay(
                    q,
                    r,
                    spec,
                    set(),
                    a,
                    rates(f, t),
                    rule="reserve",
                    overlay="staged",
                    not_before=arm,
                )
                if event:
                    last = max(last, event["exit_end"])
            return int((last - t + 900) // 60)

        if y in ("historic", "bridge"):
            blocks = []
            while lo < deadline:
                hi = min(lo + 18000, deadline)
                path = chunk(cache, s, lo, hi, 60, offline, bridge=y == "bridge")
                blocks.append(
                    verify(np.load(path), 60, lo, hi, float(spec[s]["ctVal"]))
                )
                a = np.concatenate(blocks)
                try:
                    return p.key, a[: length(a)]
                except ValueError as ex:
                    if str(ex) != "cannot resolve path " + p.key:
                        raise
                lo = hi
            raise ValueError(p.key)
        if y == "recent":
            path = cache / f"{s}_60_{lo}_{deadline}.npy"
            if not path.exists() and not offline:
                a = fetch(s, 60, lo, deadline)
                validate(a, 60, lo, deadline)
                with path.open("xb") as stream:
                    np.save(stream, a, allow_pickle=False)
            a = np.load(path)
            validate(a, 60, lo, deadline)
        else:
            yr = {
                "aug24": "2024",
                "dec24": "2024",
                "jan25": "2025",
                "dec25": "2025",
                "jan26": "2026",
            }.get(y, y)
            folder = folders[yr, s]
            m = np.load(folder / (s + ".npy"), mmap_mode="r")
            i, j = m[:, 0].searchsorted([lo, deadline])
            a = m[i:j]
            if a[-1, 0] + 60 < deadline and yr != "july":
                a = clip(folders, int(yr), s, "minutes", lo, deadline)
        require(a[0, 0] == t - 900)
        return p.key, np.array(a[: length(a)])

    with ThreadPoolExecutor(6) as pool:
        for k, a in pool.map(item, extra):
            paths[k] = a
    with out.open("xb") as stream:
        np.savez(stream, **paths)
    print(len(paths), sum(map(len, paths.values())))


if __name__ == "__main__":
    import sys

    src, bank, manifest, cache, out = map(Path, sys.argv[1:6])
    folders = {(y, s): Path(d) for y, s, d in json.loads(manifest.read_text())}
    gather(
        src,
        bank,
        folders,
        cache,
        out,
        offline="--local" in sys.argv,
        follow="--follow" in sys.argv,
    )
