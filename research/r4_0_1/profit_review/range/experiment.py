"""Pre-registered cost-aware structural-box research. All clocks are candle closes."""
import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "replay" / "range"))
import range_replay as r
from range_structure import update_structure

ARMS = ("base", "net_rr", "edge_pressure", "third_test")
BPS = (0, 2, 5)
WAIT = {"outcome": "wait", "plans": {}}
DEFAULT_COSTS = r.rules._costs

def stress_costs(bps):
    def costs(extra=0):
        w, l = DEFAULT_COSTS(extra)
        return w + bps / 10000, l + bps / 10000
    return costs

def trim(res, arm, row, state, vol_ratio):
    if arm == "base" or res["outcome"] != "trade":
        return res
    _, op, high, low, last, _ = row
    rng = res["range"]
    edge_low, edge_high = rng["low"], rng["high"]
    span, height = high-low, edge_high-edge_low
    push = None
    if arm == "edge_pressure" and span > 0 and vol_ratio is not None and vol_ratio >= 1 and abs(last-op) >= span/2:
        if last > op and last >= high - span/4 and last >= edge_high-height/4:
            push = "short"
        elif last < op and last <= low+span/4 and last <= edge_low+height/4:
            push = "long"
    plans = {}
    for side, candidates in res["plans"].items():
        if side == push or (arm == "third_test" and state["touches_low" if side == "long" else "touches_high"] < 3):
            continue
        for p in candidates:
            e, sl, tp = p["entry_price"], p["stop_loss_price"], p["take_profit_price"]
            if arm == "net_rr" and abs(tp-e)-e*p["cost_win_pct"] < abs(e-sl)+e*p["cost_loss_pct"]:
                continue
            plans.setdefault(side, []).append(p)
    return dict(res, outcome="trade" if plans else "wait", plans=plans)

def one(args):
    sym, start, end = args
    rows = r.load_rows(sym)
    native = [r.normalize_kline_bar(r.KlineBar(seq=0,ts_open=row[0],open=row[1],high=row[2],low=row[3],
        close=row[4],volume=row[5],closed=True)) for row in rows]
    tick = json.loads(r.META.read_text(encoding="utf-8"))["meta"][sym+"-USDT-SWAP"]["tick_sz"]
    books = {(a,b):r.Book(sym, "structure") for a in ARMS for b in BPS}
    stress = {b:stress_costs(b) for b in BPS}
    is_stock = sym in r.STOCK
    state = None
    for i,row in enumerate(rows):
        t = row[0]+r.MS
        if t>end:
            break
        state = update_structure(state, [native[i]], tick=tick)
        if t<start:
            continue
        assert i>=210 and state["last_ts"]==row[0]
        dt = datetime.fromtimestamp(t/1000, timezone.utc)
        eligible = not is_stock or r.cycle.range_entries_allowed(dt)
        flat = is_stock and r.cycle.range_flatten_due(dt)
        for book in books.values():
            book.observe(row, t, flat)
        results = dict.fromkeys(BPS, WAIT)
        vol_ratio = None
        if eligible and state.get("status") == "confirmed":
            frame = r.build_analysis_frame(native[max(0,i-219):i+1][::-1],160,sym,"5m",now_ms=t)
            assert frame.bars[0].ts_open==row[0]
            vol_ratio = r.rules.volume_state(frame.bars).get("ratio")
            for b in BPS:
                r.rules._costs = stress[b]
                results[b] = r.rules.decide_range(frame,tick,structure=state)
        for (a,b),book in books.items():
            res = trim(results[b],a,row,state,vol_ratio)
            book.reconcile(res,t,results[b].get("outcome")=="trade",state.get("id"))
    r.rules._costs = DEFAULT_COSTS
    summary, tickets = [], []
    for (a,b),book in books.items():
        book.finish()
        summary.append(dict(symbol=sym,arm=a,bps=b,slices=book.stats["decisions"],
                            opportunity_slices=book.stats["eligible"],signal_boxes=len(book.id_seen)))
        for item in book.all:
            assert not item.fill or item.placed < item.fill
            assert start<=item.placed<=end
            data = asdict(item)
            data.update(arm=a,bps=b,weight={"inner":1,"edge":0.5}[item.tier])
            tickets.append(data)
    return summary,tickets

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    p = argparse.ArgumentParser(parents=[r.path_options])
    p.add_argument("--phase",choices=["dev","hold"],required=True)
    p.add_argument("--workers",type=int,default=6)
    args = p.parse_args()
    phase = args.phase
    choice_path = OUT / "development_selection.json"
    if phase=="hold":
        choice = json.loads(choice_path.read_text())
        assert choice["protocol_sha256"] == digest(OUT/"protocol.md") and choice["experiment_sha256"]==digest(__file__)
    start,end = (r.START,r.HALF-r.MS) if phase=="dev" else (r.HALF,r.END)
    rows, tickets = [], []
    symbols = r.CRYPTO+r.STOCK
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for summary,ts in pool.map(one,[(s,start,end) for s in symbols]):
            rows.extend(summary)
            tickets.extend(ts)
    def write(name,data):
        (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    with (OUT/(phase+"_tickets.csv")).open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=tickets[0].keys())
        w.writeheader()
        w.writerows(tickets)
    write(phase+"_opportunities_by_symbol.json",rows)
    summary = {}
    for a in ARMS:
        summary[a]={}
        for b in BPS:
            checks=[t for t in rows if (t["arm"],t["bps"])==(a,b)]
            ts=[t for t in tickets if (t["arm"],t["bps"])==(a,b)]
            closed=[t for t in ts if t["net_r"] is not None]
            bybox=defaultdict(float)
            for t in closed:
                bybox[t["symbol"]+" "+t["box_id"]]+=t["weight"]*t["net_r"]
            net=sum(bybox.values())
            counts=Counter(t["result"] for t in ts)
            summary[a][b]=dict(slices=sum(x["slices"] for x in checks),opportunity_slices=sum(x["opportunity_slices"] for x in checks),
                signal_boxes=sum(x["signal_boxes"] for x in checks),placed=len(ts),filled=sum(bool(t["fill"]) for t in ts),
                closed=len(closed),TP1=counts["TP1"],SL=counts["SL"],other_flat=counts["session_flat"],open_end=counts["open_at_end"],
                pending_end=counts["pending_at_end"],closed_boxes=len(bybox),weighted_net_R=round(net,6),
                equal_net_R=round(sum(t["net_r"] for t in closed),6),without_best_box_R=round(net-max(bybox.values()),6) if bybox else None,
                box_weighted_net_R={k:round(v,6) for k,v in bybox.items()})
    write(phase+"_summary.json",summary)
    if phase=="dev":
        eligible=[a for a in ARMS[1:] if all(summary[a][b]["closed_boxes"]>=5 and summary[a][b]["weighted_net_R"]>0 for b in [0,2])
            and summary[a][2]["weighted_net_R"]>summary["base"][2]["weighted_net_R"]]
        selected=max(eligible,key=lambda a:summary[a][2]["weighted_net_R"]) if eligible else None
        write(choice_path.name,dict(protocol_sha256=digest(OUT/"protocol.md"),experiment_sha256=digest(__file__),eligible=eligible,selected=selected))
    else:
        def passes(a):
            return bool(a and all(summary[a][b]["closed_boxes"]>=5 and summary[a][b]["weighted_net_R"]>0 for b in [0,2])
                            and summary[a][2]["without_best_box_R"]>0)
        write("holdout_decision.json",dict(**choice,holdout_pass=passes(choice["selected"])))
    src=[OUT/"protocol.md",Path(__file__),r.HERE/"range_replay.py",r.REPO/"auto_trade_cycle.py",r.REPO/"brooks_rules.py",
        r.REPO/"range_structure.py",r.META]+[r.DATA/(s+"-USDT-SWAP_5m.jsonl.gz") for s in symbols]
    write(phase+"_manifest.json",dict(start=r.clock(start),end=r.clock(end),sources={str(x):digest(x) for x in src}))
    for a in ARMS:
        print(phase,a,[(b,summary[a][b]["opportunity_slices"],summary[a][b]["filled"],summary[a][b]["closed_boxes"],summary[a][b]["weighted_net_R"]) for b in BPS])

if __name__=="__main__":
    main()
