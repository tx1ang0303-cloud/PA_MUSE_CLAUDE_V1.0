"""PA68. Limit-price study with original signal budgets and actual settlement timing."""

import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory

from attempt_run import inventory
from balance_study import StudyTape
from cash67_engine import simulate
from cash67_study import record, signature
from chain_study import iso
from compare import export, loadcsv
from ladder65_study import load_data
from older_study import limits
from proof66_batch import books
from quota_stream import CASES
from quote68_price import MODES, POLICIES, make, manifest
from verify_minute import require, same

PANELS = (
    ("history", "ny"),
    ("aligned", "ny"),
    ("original", "fresh"),
    ("original", "extra"),
    ("original", "shared"),
)
RULES = ("raw", *(p + "_" + a for p in POLICIES for a in ("cap", "free")))


def pair(r, old, cap):
    common = r.tx.keys() & old.tx.keys()
    absent = old.tx.keys() - r.tx.keys()
    added = r.tx.keys() - old.tx.keys()
    if cap:
        require(not added and r.bids.keys() <= old.bids.keys())
        for k, (t, v, n) in r.bids.items():
            require(old.bids[k][0] == t and old.bids[k][1] >= v and old.bids[k][2] >= n)
    for k in common:
        x, y = r.tx[k], old.tx[k]
        require(
            x["side"] == y["side"]
            and x["entry_time"] >= y["entry_time"]
            and x["side"] * (x["entry"] - y["entry"]) <= 0
        )
    improved = sum(r.tx[k]["entry"] != old.tx[k]["entry"] for k in common)
    saved = -fsum(min(0.0, old.tx[k]["net"]) for k in sorted(absent))
    missed = fsum(max(0.0, old.tx[k]["net"]) for k in sorted(absent))
    changed = fsum(r.tx[k]["net"] - old.tx[k]["net"] for k in sorted(common))
    extra = fsum(r.tx[k]["net"] for k in sorted(added))
    same(saved - missed + changed + extra, r.v["net"] - old.v["net"])
    return {
        "improved": improved,
        "saved": saved,
        "missed": missed,
        "changed": changed,
        "additional": extra,
        "trim": sum(bool(x["trim"]) for x in r.tx.values()),
    }


def study(root, scores, paths, signals, group, panel, mode, dest):
    db, folder, seq, s, _ = load_data(root, (scores, paths), group, panel)
    old = {
        signature(x): x
        for x in loadcsv(root / "parent67.csv")
        if x["group"] == group and x["panel"] == panel and x["mode"] == mode
    }
    out = defaultdict(list)
    with StudyTape(folder) as tape:
        v, b = books(db, seq, group, panel, tape, signals)[mode]
        variants = {}
        for policy in POLICIES:
            u, c, trace = make(v, b, seq, tape, mode, policy)
            variants[policy] = u, c
            if panel != "shared":
                for row in trace:
                    k = row["key"]
                    e = c.bank["halves"].get(k)
                    p = db.plans[k]
                    entry = e["entry"] if e else None
                    out["quotes"].append(
                        dict(
                            group=group,
                            panel=panel,
                            rank=int(s[k]["rank"]),
                            **row,
                            entry_px=entry,
                            end=e["exit_end"] if e else 0,
                            first=e["first"] if e else 0,
                            trim=e["trim"] if e else 0,
                            final=e["final_px"] if e else None,
                            why_exit=e["reason"] if e else None,
                            stop_end=e["stop"] if e else None,
                            second=int(e is not None and e["final_px"] == p.target),
                        )
                    )
        for pool in ("primary",) if group == "history" else ("primary", "recent"):
            bounds = limits(group, pool)
            starts = bounds[:-1] if group == "aligned" else bounds[:1]
            for n in (12, 24):
                arm = "main" if n == 12 else "wide"
                for i, t in enumerate(starts):
                    if i and n == 24:
                        break
                    part = [p for p in seq if p.end >= t and int(s[p.key]["rank"]) <= n]
                    for fee, extra in CASES:
                        tag = {
                            "group": group,
                            "panel": panel,
                            "pool": pool,
                            "arm": arm,
                            "mode": mode,
                            "fee": fee,
                            "extra": extra,
                        }
                        ref = old.pop(signature(dict(**tag, start=iso(t))))
                        base = None
                        for kind in RULES:
                            if kind == "raw":
                                a, book, block, prior = v, b, part, None
                            else:
                                name, armtype = kind.split("_")
                                a, book = variants[name]
                                block = [p for p in part if p.key in a.pending]
                                prior = base.bids if armtype == "cap" else None
                            r, state = simulate(
                                a,
                                book,
                                block,
                                t,
                                (fee, extra),
                                "capped" if prior is not None else "bridge",
                                prior,
                            )
                            if kind == "raw":
                                base = r
                                for field, x in r.v.items():
                                    same(x, ref[field])
                            record(
                                out,
                                tag,
                                a,
                                book,
                                r,
                                state,
                                base,
                                kind,
                                t,
                                bounds,
                                starts,
                                i,
                            )
                            out["accounts"][-1].update(pair(r, base, prior is not None))
                    if group == "aligned":
                        print(mode, arm, pool, i, flush=True)
    require(not old)
    dest.mkdir()
    for k, rows in out.items():
        if rows:
            export(dest / (k + ".csv"), rows)
    print(group, panel, mode, len(out["accounts"]), flush=True)
    return dest


def merge(parts, dest):
    dest.mkdir()
    for name in sorted({f.name for p in parts for f in p.glob("*.csv")}):
        header = None
        with (dest / name).open("x", encoding="utf-8-sig", newline="") as out:
            for p in parts:
                f = p / name
                if not f.exists():
                    continue
                with f.open(encoding="utf-8-sig", newline="") as src:
                    row = next(src)
                    if header is None:
                        header = row
                        out.write(row)
                    require(row == header)
                    out.writelines(src)


def run(root, scores, paths, signals, dest, expected=None):
    manifest()
    with TemporaryDirectory(dir=dest.parent) as cache:
        with ProcessPoolExecutor(4) as pool:
            todo = [
                pool.submit(
                    study,
                    root,
                    scores,
                    paths,
                    signals,
                    g,
                    p,
                    mode,
                    Path(cache) / f"{g}_{p}_{mode}",
                )
                for g, p in sorted(PANELS)
                for mode in MODES
            ]
            parts = [j.result() for j in todo]
        merge(parts, dest)
    rows = loadcsv(dest / "accounts.csv")
    require(len(rows) == len({x["uid"] for x in rows}) == 720 * len(RULES))
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
