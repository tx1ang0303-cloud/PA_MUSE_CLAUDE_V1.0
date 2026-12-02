"""Export every net_rr decision before order/position occupancy, without account or exchange calls."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import json
import sys
import argparse

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"range"),str(HERE.parents[1]/"replay"/"range")]
import experiment as e

def cli():
    parser=argparse.ArgumentParser(parents=[e.r.path_options])
    parser.add_argument("--out","--output",type=Path,default=HERE)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    if args.workers<1:parser.error("--workers must be positive")
    return args

def worker(args):
    sym,begin,end=args
    e.ARMS=("net_rr",)
    e.BPS=(0,2,5)
    costs={b:e.stress_costs(b)(0) for b in e.BPS}
    observed=[]
    ledger=[]
    constructor_order=iter(e.BPS)
    original=e.r.Book
    class Capture:
        def __init__(self,symbol,variant):
            assert sym==symbol and variant=="structure"
            self.fee=next(constructor_order)
            self.stats=Counter()
            self.id_seen=set()
            self.all=[]
            self.last_t=begin-e.r.MS
            self.count=0
            observed.append(self)
        def observe(self,row,t,force_flat=False):
            assert row[0]+e.r.MS==t
        def reconcile(self,res,t,base_eligible,box):
            assert t==self.last_t+e.r.MS and begin<=t<=end
            self.count+=1
            self.last_t=t
            if res.get("outcome")!="trade":
                return
            plans=[]
            for side,tiers in res["plans"].items():
                for p in tiers:
                    cw,cl=costs[self.fee]
                    assert abs(cw-p["cost_win_pct"])<1e-9 and abs(cl-p["cost_loss_pct"])<1e-9
                    item=dict(side=side,tier=p["range_tier"],entry=p["entry_price"],stop=p["stop_loss_price"],
                        tp1=p["take_profit_price"],tp2=p["take_profit_price_2"],tp3=p["take_profit_price_3"],
                        stages=p["stop_stages"],cw=p["cost_win_pct"],cl=p["cost_loss_pct"],expectancy_r=p["expectancy_r"])
                    plans.append(item)
            assert plans and len({(p["side"],p["tier"]) for p in plans})==len(plans)
            shape=res["range"]
            assert box and shape["height"]>0
            ledger.append(dict(symbol=sym,bps=self.fee,t=t,box=box,height=shape["height"],plans=plans))
        def finish(self):
            assert self.last_t==end and self.count==1+(end-begin)//e.r.MS
    try:
        e.r.Book=Capture
        e.one((sym,begin,end))
    finally:
        e.r.Book=original
    assert len(observed)==3
    return {str(q.fee):q.count for q in observed},ledger

if __name__=="__main__":
    args=cli()
    OUT=args.out.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    syms=e.r.CRYPTO+e.r.STOCK
    start=e.r.START;end=min(e.r.load_rows(s)[-1][0]+e.r.MS for s in syms)
    expected=1+(end-start)//e.r.MS
    counts={};allrows=[]
    tasks=[(s,start,end) for s in syms]
    if args.workers==1:
        runs=list(map(worker,tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:runs=list(pool.map(worker,tasks))
    for s,(tally,rows) in zip(syms,runs):
        counts[s]=tally
        allrows.extend(rows)
    assert len({(q["symbol"],q["t"],q["bps"]) for q in allrows})==len(allrows)
    allrows.sort(key=lambda q:(q["t"],q["bps"],q["symbol"]))
    path=OUT/"desired.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0) as dest:
        for q in allrows:dest.write((json.dumps(q,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode("utf8"))
    total=len(syms)*3*expected
    nonempty=Counter(q["bps"] for q in allrows)
    manifest=dict(arm="net_rr",source="Real decide_range, then frozen experiment.trim before size/position/order occupancy; original Book replaced with only an intent observer.",
        description="Each sparse row lists every desired side and tier on the given bar close. Missing (symbol,bps,t) anywhere on the complete grid is WAIT, including session blocks. No entry before following 5m OHLC.",
        start_ms=start,end_ms=end,step_ms=e.r.MS,start_BJ=e.r.clock(start),end_BJ=e.r.clock(end),symbols=syms,
        bps=[0,2,5],expected_per_symbol_cost=expected,asserted_regular_contiguous_decisions_by_symbol_cost=counts,
        total_grid=total,nonempty=len(allrows),wait=total-len(allrows),nonempty_by_bps=nonempty,
        sha256={p.name:e.digest(p) for p in [path,Path(__file__),Path(e.__file__),e.r.REPO/"brooks_rules.py",e.r.REPO/"range_structure.py",e.r.META]},
        quoted_weight={"inner":1,"edge":0.5},range_reprice_frac=e.r.cycle.RANGE_REPRICE_FRAC)
    (OUT/"desired_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf8")
    print(start,end,expected,total,nonempty,len(allrows))
