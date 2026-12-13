"""Generate per-plan research paths before any quota or account selection."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from attempt_run import inventory
from balance_study import StudyTape
from compare import export
from cushion_panel import at
from ladder65_geometry import SOURCE
from ladder65_study import load_data
from legs_inputs import rates
from older_archive import RIGHT
from proof66_entry import METHODS, STYLES, decide, levels, manifest
from quota_stream import least_pair
from recent_inputs import END
from regime_study import replay
from rotate_study import ledger
from runner_ledger import Valuation
from step_paths import simulate
from verify_minute import require, same
from window_order import Pending


def build(p, row, tape, style, receipt=None):
    if style not in (*STYLES, "turn") or style == "now":
        raise ValueError("bad trial")
    if style == "now_guard":
        return simulate(p, row, tape, "proof66_protect")
    if receipt is None or not receipt.hit:
        raise ValueError("unfilled order")
    a, f = tape.prices("range", p.symbol)
    return replay(
        p,
        row,
        tape.meta,
        set(),
        a,
        rates(f, p.end),
        rule="reserve",
        overlay="staged",
        not_before=receipt.armed,
        wait_minutes=15,
        take_bounce=True,
        trial="proof66_turn"
        if style == "turn"
        else "proof66_protect"
        if style == "paid_guard"
        else "cushion_cost",
        entry_test="proof66_recapture" if style == "reclaim" else "proof66_post",
    )


def lock_log(out, tag, e):
    ident = dict(
        **tag,
        entry=e["entry"],
        end=e["exit_end"],
        first=e["first"],
        trim=e["trim"],
        side=e["side"],
    )
    for values in e.get("locks", []):
        out["early"].append(
            dict(
                **ident,
                begin=e["entry_time"],
                mode="equity_pre",
                **dict(
                    zip(
                        (
                            "time",
                            "mark",
                            "funding",
                            "reserve",
                            "before",
                            "after",
                            "armed",
                        ),
                        values,
                        strict=True,
                    )
                ),
            )
        )
    for values in e.get("edits", []):
        out["tail"].append(
            dict(
                **ident,
                entry_time=e["entry_time"],
                mode="cohort_close",
                half=e["half"],
                **dict(
                    zip(
                        (
                            "t",
                            "mark",
                            "anchor",
                            "gross",
                            "turnover",
                            "funding",
                            "reserve",
                            "before",
                            "after",
                        ),
                        values,
                        strict=True,
                    )
                ),
            )
        )


def record(book, p, risk):
    k = p.key
    e = book.bank["halves"][k]
    spec = book.tape.meta[p.symbol]
    qty = least_pair(p, spec)[0]
    scale = qty * float(spec["ctVal"]) * risk
    q = book.quote("halves", k, qty, 14, 0)
    hard = book.quote("halves", k, qty, 19, 5)
    if q.info["peak"] > 1e-9:
        rise = int(np.where(q.delta.cumsum() > 1e-9)[0][0]) + 1
    else:
        rise = 0
    first = q.info["first"]
    return {
        "net": q.net / scale,
        "hard": hard.net / scale,
        "positive": rise,
        "peak": q.info["peak"] / scale,
        "back": q.info["giveback"] / scale,
        "entry": e["entry"],
        "entry_time": e["entry_time"],
        "duration": (e["exit_end"] - e["entry_time"]) // 60,
        "reason": e["reason"],
        "one": first,
        "two": q.info["second"],
        "trim": e["trim"],
        "stop": e["stop"],
        "last": e["final_px"],
        "loss": int(q.net < 0),
    }


def task(root, scores, paths, dest, group, panel, name):
    db, folder, seq, s, m = load_data(root, (scores, paths), group, panel)
    out = defaultdict(list)
    nodes = {}
    with StudyTape(folder) as tape:
        base = ledger(root, db, tape, group)
        bank = {style: {} for style in STYLES}
        views = {x: Valuation(tape, {"halves": bank[x]}) for x in STYLES}
        for p in seq:
            k = p.key
            o = base.bank["halves"].get(k)
            tick = float(tape.meta[p.symbol]["tickSz"])
            data, _ = tape.prices("range", p.symbol)
            x = at(data, p.end, p.expiry)
            require(len(x) == 15)
            fill, hurdle = levels(p, tick)
            if o:
                same(o["entry"], fill)
            receipts = {a: decide(p, tick, a, x, owner="system") for a in METHODS}
            tag = {
                "source": name,
                "key": k,
                "symbol": p.symbol,
                "market": p.market,
                "stamp": p.end,
                "rank": s[k]["rank"],
            }
            for a, r in receipts.items():
                out["pending"].append(
                    dict(
                        **tag,
                        method=a,
                        trigger=p.entry,
                        collar=fill,
                        hurdle=hurdle,
                        **asdict(r),
                    )
                )
            events = {}
            for style in STYLES:
                rec = receipts.get(style.removesuffix("_guard"))
                hit = rec.hit if rec else o["entry_time"] if o else 0
                if not hit:
                    continue
                require(o and hit >= o["entry_time"])
                e = o if style == "now" else build(p, db.table[k], tape, style, rec)
                if style.endswith("_guard"):
                    require(e and e["trial"] == "proof66_protect")
                if not (
                    e
                    and e["entry_time"] == hit
                    and not e["missing"]
                    and e["exit_end"] <= (RIGHT if name == "early" else END)
                ):
                    raise ValueError(
                        (
                            style,
                            k,
                            hit,
                            None
                            if not e
                            else (e["entry_time"], e["exit_end"], e["missing"]),
                        )
                    )
                same(e["initial_stop"], p.stop)
                require(p.side * (e["stop"] - p.stop) >= 0)
                if rec:
                    require(o["entry_time"] < rec.armed <= hit < p.expiry)
                    same(e["entry"], fill if style == "reclaim" else p.entry)
                if style.endswith("_guard"):
                    ref = events[style.removesuffix("_guard")]
                    require(
                        e["entry_time"] == ref["entry_time"]
                        and e["exit_end"] <= ref["exit_end"]
                    )
                    lock_log(out, dict(**tag, style=style), e)
                bank[style][k] = events[style] = e
                out["marks"].append(
                    dict(
                        **tag,
                        style=style,
                        **record(views[style], p, float(m[k]["risk"])),
                    )
                )
            nodes[k] = {
                "pending": {
                    a: asdict(r.reserve(p, db.caps[k])) for a, r in receipts.items()
                },
                "events": events,
            }
    (dest / f"{name}.json").write_text(
        json.dumps(
            nodes,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
            default=lambda x: x.item(),
        ),
        encoding="utf8",
    )
    print(name, len(nodes), len(out["marks"]), flush=True)
    return dict(out)


def layout(db, seq, group, panel, tape, dest):
    names = (
        ("early",)
        if group == "history"
        else ("ny", "extra")
        if panel == "shared"
        else (panel,)
    )
    values = {}
    for name in names:
        for k, v in json.loads((dest / f"{name}.json").read_bytes()).items():
            require(k not in values)
            values[k] = v
    for p in seq:
        require(p.key in values)
    for style in STYLES:
        cand = style.removesuffix("_guard")
        pending = dict(db.pending)
        events = {}
        for p in seq:
            k = p.key
            value = values[k]
            if cand != "now":
                pending[k] = Pending(**value["pending"][cand])
            if style in value["events"]:
                events[k] = value["events"][style]
        yield (
            style,
            SimpleNamespace(**dict(vars(db), pending=pending)),
            Valuation(tape, {"halves": events}),
        )


def run(root, scores, paths, dest, expected=None):
    manifest()
    dest.mkdir()
    out = defaultdict(list)
    with ProcessPoolExecutor(4) as pool:
        future = [
            pool.submit(task, root, scores, paths, dest, *args) for args in SOURCE
        ]
        for f in future:
            for k, v in f.result().items():
                out[k].extend(v)
    for k, rows in sorted(out.items()):
        export(dest / (k + ".csv"), rows)
    if expected:
        require(inventory(dest) == inventory(expected))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
