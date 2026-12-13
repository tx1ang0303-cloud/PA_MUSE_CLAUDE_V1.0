"""After examining the directional comparison, isolate the two families on PA68's five-slot accounts."""

import sys
from collections import defaultdict
from pathlib import Path

from attempt_run import inventory
from balance_study import StudyTape
from cash67_engine import simulate
from cash67_study import record, signature
from chain_study import iso
from compare import export, loadcsv
from edge69_signal import PANELS, manifest
from ladder65_study import load_data
from older_study import limits
from proof66_batch import books
from quota_stream import CASES
from quote68_check import check
from quote68_price import MODES
from verify_minute import require, same


def choose(seq, s, start, family):
    if family not in ("raw", "continuation", "rejection"):
        raise ValueError("bad family")
    out = []
    for p in seq:
        if p.end < start or int(s[p.key]["rank"]) > 12:
            continue
        label = s[p.key]["family"]
        require(
            label == ("rejection" if p.setup == "range_failure" else "continuation")
            and int(s[p.key]["pattern"]) == 1
        )
        if family == "raw" or family == label:
            out.append(p)
    return out


def attribution(edge, signals, out):
    marks = {
        x["key"]: x
        for x in loadcsv(edge / "marks.csv")
        if x["panel"] == "ny"
        and x["arm"] == "main"
        and x["horizon"] == "60"
        and x["pattern"] == "1"
    }
    require(len(marks) == 313)
    plans = {
        x["key"]: x
        for x in loadcsv(signals / "pending.csv")
        if x["source"] == "ny" and x["method"] == "paid"
    }
    for a in out["accounts"]:
        if (a["group"], a["mode"], a["fee"], a["extra"]) != (
            "aligned",
            "paid_guard",
            14,
            0,
        ) or a["rule"] == "raw":
            continue
        rows = [
            x
            for x in marks.values()
            if x["family"] == a["rule"]
            and (a["pool"] == "primary" or x["recent"] == "1")
        ]
        fills = {x["key"]: x for x in out["trades"] if x["uid"] == a["uid"]}
        require(len(rows) == a["candidates"] and len(fills) == a["n"])
        require(
            sum(plans[x["key"]]["code"] == "trigger" for x in rows) == a["eligible"]
        )
        for x in rows:
            k = x["key"]
            require(
                x["valid"] == "1" and (k not in fills or plans[k]["code"] == "trigger")
            )
            out["attribution"].append(
                {
                    "uid": a["uid"],
                    "pool": a["pool"],
                    "key": k,
                    "day": x["date"],
                    "symbol": x["symbol"],
                    "family": x["family"],
                    "market": x["market"],
                    "code": plans[k]["code"],
                    "hour_bp": x["net"],
                    "filled": int(k in fills),
                    "pnl_usdt": fills[k]["net"] if k in fills else None,
                }
            )


def run(root, scores, paths, signals, ref, edge, dest, expected=None):
    manifest()
    controls = {
        signature(r): r
        for r in loadcsv(ref / "accounts.csv")
        if r["rule"] == "raw"
        and r["arm"] == "main"
        and r["panel"] != "shared"
        and r["start"] == iso(limits(r["group"], r["pool"])[0])
    }
    out = defaultdict(list)
    for group, panel in (*PANELS, ("history", "ny")):
        db, folder, seq, s, _ = load_data(root, (scores, paths), group, panel)
        with StudyTape(folder) as tape:
            views = books(db, seq, group, panel, tape, signals)
            for pool in ("primary",) if group == "history" else ("primary", "recent"):
                bounds = limits(group, pool)
                t = bounds[0]
                blocks = {
                    kind: choose(seq, s, t, kind)
                    for kind in ("raw", "continuation", "rejection")
                }
                require(
                    len(blocks["raw"])
                    == len(blocks["continuation"]) + len(blocks["rejection"])
                )
                for mode in MODES:
                    v, b = views[mode]
                    for case in CASES:
                        tag = {
                            "group": group,
                            "panel": panel,
                            "arm": "main",
                            "pool": pool,
                            "mode": mode,
                            "fee": case[0],
                            "extra": case[1],
                        }
                        target = controls.pop(signature(dict(**tag, start=iso(t))))
                        base = None
                        for kind, part in blocks.items():
                            r, state = simulate(v, b, part, t, case, "bridge")
                            if kind == "raw":
                                base = r
                                for k, x in r.v.items():
                                    same(target[k], x)
                            record(
                                out, tag, v, b, r, state, base, kind, t, bounds, [t], 0
                            )
                            item = out["accounts"][-1]
                            item.update(
                                candidates=len(part),
                                eligible=sum(p.key in b.bank["halves"] for p in part),
                                trim=sum(bool(x["trim"]) for x in r.tx.values()),
                            )
    require(not controls and len(out["accounts"]) == 378)
    attribution(edge, signals, out)
    dest.mkdir()
    for name, rows in sorted(out.items()):
        export(dest / (name + ".csv"), rows)
    result = defaultdict(list)
    check(root, dest, result, 378)
    export(dest / "audit.csv", result["audit"])
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
