"""Potential range runner extensions, including non-trade results matching an earlier eligible box."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
from datetime import datetime,timezone
import json,gzip
import argparse
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"range"),str(HERE.parents[1]/"replay"/"range")]
import experiment as x
from range_structure import update_structure

def run(args):
    sym,start,end,desired=args
    bars=x.r.load_rows(sym); stock=sym in x.r.STOCK
    nb=[x.r.normalize_kline_bar(x.r.KlineBar(seq=0,ts_open=d[0],open=d[1],high=d[2],low=d[3],close=d[4],volume=d[5],closed=True)) for d in bars]
    tick=float(json.loads(x.r.META.read_text(encoding="utf8"))["meta"][sym+"-USDT-SWAP"]["tick_sz"])
    inst=sym+"-USDT-SWAP"
    costs={b:x.stress_costs(b) for b in x.BPS}
    # No candidate can own a box before the first filtered quote on its ledger.
    first={}
    with gzip.open(desired,"rt",encoding="utf8") as file:
        for q in map(json.loads,file):
            if q["symbol"]==sym:first.setdefault((q["bps"],q["box"]),q["t"])
    st=None;geom={};events=[]
    def capture(inst_id, side, tp3, edge, stop, logger):
        assert inst_id==inst
        events.append(dict(symbol=sym,bps=fee,t=t,box=box,side=side,tp3=tp3,edge=edge,stop=stop,
            raw_outcome=res.get("outcome"),structure_status=st["status"]))
        return True
    c=x.r.cycle
    c.POOL=[dict(inst=inst,tick_sz=tick)]
    c.trade_guard.extend_runner=capture
    c.log=lambda *args:None
    for i,d in enumerate(bars):
        t=d[0]+x.r.MS
        if t>end:break
        st=update_structure(st,[nb[i]],tick=tick)
        if t<start or (stock and not c.range_entries_allowed(datetime.fromtimestamp(t/1000,timezone.utc))):continue
        box=st.get("id")
        active=[b for b in x.BPS if first.get((b,box),end+1)<t]
        if not active:continue
        if box not in geom:
            h,l=float(st["high"]),float(st["low"])
            geom[box]=dict(high=h,low=l,height=round(h-l,8),structure_id=box)
        assert geom[box]["high"]==st["high"] and geom[box]["low"]==st["low"]
        look=nb[max(0,i-219):i+1][::-1]
        # Same closed input; process only bars with native push. Full native decision below checks preflight.
        push=x.r.rules.bar_push(look,x.r.rules.volume_state(look))
        if not push:continue
        frame=x.r.build_analysis_frame(look,160,sym,"5m",now_ms=t)
        for fee in active:
            x.r.rules._costs=costs[fee];res=x.r.rules.decide_range(frame,tick,structure=st)
            res=x.trim(res,"net_rr",d,st,None)
            # pa_rules_run attaches this field to the raw decision before sending to the cycle.
            res["k1_close"]=float(frame.bars[0].close)
            state=dict(range=geom[box],filled={side:dict(structure_id=box) for side in ["short","long"]})
            c._maybe_release_runner(inst,state,res)
    return events
if __name__=="__main__":
    parser=argparse.ArgumentParser(parents=[x.r.path_options])
    parser.add_argument("--out","--output",type=Path,default=HERE)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--desired",type=Path)
    args=parser.parse_args()
    if args.workers<1:parser.error("--workers must be positive")
    OUT=args.out.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    desired=(args.desired or OUT/"desired.jsonl.gz").resolve()
    syms=x.r.CRYPTO+x.r.STOCK
    end=min(x.r.load_rows(s)[-1][0]+x.r.MS for s in syms)
    tasks=[(s,x.r.START,end,desired) for s in syms]
    if args.workers==1:
        runs=list(map(run,tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:runs=list(ex.map(run,tasks))
    rows=[q for group in runs for q in group]
    rows.sort(key=lambda q:(q['t'],q['bps'],q['symbol']))
    f=OUT/"runner_events.jsonl"
    f.write_text("".join(json.dumps(q,separators=(",",":"))+"\n" for q in rows),encoding="utf8")
    meta=dict(rows=len(rows),by_cost=dict(Counter(q['bps'] for q in rows)),by_status=dict(Counter(q['structure_status'] for q in rows)),
        start=x.r.clock(x.r.START),end=x.r.clock(end),method="Potential native _maybe_release_runner extensions, latest bar close; previously quotable same box for that cost. Matching held box/side at decision time, active TP3 and untriggered state must still be checked by caller.",
        sha256={p.name:x.digest(p) for p in [f,Path(__file__),desired,x.r.REPO/'auto_trade_cycle.py']})
    (OUT/"runner_events_manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(meta)
