"""Offline SOXL earlier confirmation using completed micro-bars and frozen two 5m setup bars."""
import argparse,json,sys,os
from pathlib import Path
from datetime import datetime
from collections import Counter
from math import isfinite
p=argparse.ArgumentParser()
p.add_argument("--repo",type=Path,required=True)
p.add_argument("--out",type=Path,required=True)
p.add_argument("dirs",nargs="+",type=Path)
args=p.parse_args()
sys.path.insert(0,str(args.repo))
for k in tuple(os.environ):
    if k.startswith(("PA_","OKX_")): del os.environ[k]
def offline(event,args):
    if event.startswith("socket.") or event in ("subprocess.Popen","os.system","os.exec","os.posix_spawn"):
        raise RuntimeError("offline "+event)
sys.addaudithook(offline)
from research import soxl_trend as model
from research import soxl_trend_replay as replay

def detect_early(five,quarter,micro,asof_ms,period,require_net_room=False):
    """Only inspect fully completed data. One event per developing 5m interval
    is enforced by the caller. No hooks to account, execution or API."""
    if type(asof_ms) is not int or asof_ms<=0 or period not in (15,60) or asof_ms%(period*1000): return None
    step=period*1000
    start=(asof_ms-1)//model.FIVE*model.FIVE
    n=(asof_ms-start)//step
    if n<2:return None
    f=model._window(five,start,model.FIVE,2)
    q=model._window(quarter,asof_ms//model.QUARTER*model.QUARTER,model.QUARTER,20)
    m=model._window(micro,asof_ms,step,n)
    if not f or not q or not m:return None
    delta=4*sum(x[4] for x in q[-5:])-sum(x[4] for x in q)
    if not delta:return None
    sign=1 if delta>0 else -1
    high,low,close=model._hlc(f[0],sign)
    _,test,retreat=model._hlc(f[1],sign)
    if not(test<=low<retreat<close):return None
    stop,target=test-1,high
    known=[model._hlc(x,sign) for x in m]
    if any(lo<=stop or hi>=target for hi,lo,_ in known):return None
    ref=known[-1][2]
    if ref<=max(retreat,known[-2][0]):return None
    if require_net_room:
        # Net target >= net loss at the reference after assumed 10 bp round-trip.
        # Exact integer arithmetic. Rechecked at replay fill by recording realized outcome.
        if 10000*(target-ref)<10000*(ref-stop)+20*abs(ref):return None
    return dict(model="soxl_intrabar_pullback_v2",symbol=model.SYMBOL,asof_ms=asof_ms,
                confirm_seconds=period,side="long" if sign==1 else "short",
                reference_ticks=ref*sign,stop_ticks=stop*sign,target_ticks=target*sign,research_only=True)

def candidates(x,period,require_net_room):
    five,quarter=replay.bars(x,300),replay.bars(x,900)
    micro=replay.bars(x,period)
    result=[];n=0
    for start in range(20*900,len(x)-300,300):
        for nbar in range(2,300//period+1):
            t=start+nbar*period
            et=datetime.fromtimestamp(replay.T+t,replay.ET)
            if et.weekday()>=5 or et.date()<replay.START.date() or et.strftime('%m-%d')=='11-26':continue
            end=780 if et.strftime('%m-%d')=='11-27' else 960
            if not 585<=et.hour*60+et.minute<end-60:continue
            i,j=t//period,t//900
            n+=1
            k=start//300
            r=detect_early(five[k-2:k],quarter[j-20:j],micro[i-nbar:i],(replay.T+t)*1000,period,require_net_room)
            if r:
                result.append(dict(r,t=t,et=et.isoformat(),month='first30' if et.month==10 or(et.month==11 and et.day<6) else 'last30',
                                   lead_seconds=300-nbar*period))
                break
    return n,result
def stats(xs):
    ys=[x for x in xs if x["state"]=="filled"]
    gross=[z["gross_bp"] for z in ys]
    out={"signals":len(xs),"fills":len(ys),"days":len({x["et"][:10] for x in ys}),"exits":dict(Counter(x["reason"] for x in ys))}
    for fee in [0,10,15]:
        net=[r-fee for r in gross]
        peak=equity=drawdown=0.0
        for v in net:
            equity+=v;peak=max(peak,equity);drawdown=max(drawdown,peak-equity)
        out[str(fee)]={"mean":sum(net)/len(net) if net else None,"wins":sum(v>0 for v in net),
                       "sum":sum(net),"dd_bp_equal_notional":drawdown}
    return out

def main():
    x,meta=replay.load(args.dirs)
    results={"source_days":len(meta),"source_trades":sum(v["rows"] for v in meta),"models":{}}
    for period in (15,60):
        # Exact existing V6.1.3 baseline, then fixed early detector with/without a net reward filter.
        for name in ("close","early","early_room"):
            n,rows=replay.candidates(x,period) if name=="close" else candidates(x,period,name=="early_room")
            for delay in (5,60):
                tr=replay.account(x,rows,delay)
                key=f"{name}/{period}s/delay{delay}"
                results["models"][key]={"evaluations":n,"all":stats(tr),
                    "first30":stats([v for v in tr if v["month"]=="first30"]),"last30":stats([v for v in tr if v["month"]=="last30"]),
                    "trace":tr}
                print(key,results["models"][key]["all"],flush=True)
    args.out.write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf8")
if __name__=="__main__":main()
