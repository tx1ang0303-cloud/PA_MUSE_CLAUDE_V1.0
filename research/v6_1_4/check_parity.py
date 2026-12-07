"""Offline comparison of two revisions' trend scanning against the frozen eight-coin 30D replay."""
import os, sys, logging, json, time, gzip, hashlib, argparse, statistics, bisect, threading
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
p=argparse.ArgumentParser()
for key in ("repo","data","out"): p.add_argument(key,type=Path)
p.add_argument("--timing",action="store_true",help="5 trials, independent 0.05 s waits per simulated public read")
p.add_argument("--days",type=int,default=30)
a=p.parse_args()
assert 1<=a.days<=30
repo=a.repo.resolve(); data=a.data.resolve(); out=a.out.resolve()
out.parent.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(repo),str(repo/"PA_Agent")]
for k in tuple(os.environ):
    if k.startswith(("PA_", "OKX_")): del os.environ[k]
os.environ.update(PA_ENTRY_PROFILE="macro_trend_3r",PA_FIRST_ENTRY_STRENGTH_MODE="structural",PA_EQUATION_INCLUDE_COSTS="1")
def offline(e,args):
    if e.startswith("socket.") or e in ("subprocess.Popen","os.system","os.exec","os.posix_spawn"):
        raise RuntimeError("offline "+e)
sys.addaudithook(offline)
logging.disable(logging.CRITICAL)
import pa_rules_run as r
from pa_agent.data.base import KlineBar,normalize_kline_bar
from research.range_mtf_pool import POOL
m=60000
dur={"5m":5*m,"15m":15*m,"1h":60*m,"4h":240*m,"1d":1440*m}
end=1796570100000
start=end-a.days*dur["1d"]
pool=[s.split("-")[0]+":"+str(v["tick_size"]) for s,v in POOL.items() if v["asset_type"]=="crypto"]
assert len(pool)==8
index={}; snapshots={};files={}
for spec in pool:
    sym=spec.split(":")[0]
    z=(data/f"{sym}.json.gz").read_bytes()
    files[sym]=hashlib.sha256(z).hexdigest()
    series={k.lower():arr for k,arr in json.loads(gzip.decompress(z)).items()}
    five={x[0]:x for x in series["5m"]}
    for tf in ("15m","1h"):
        step=dur[tf]
        series[tf]=[]
        for t in range((min(five)+step-1)//step*step,end-step+1,step):
            bars=[five[b] for b in range(t,t+step,5*m)]
            series[tf].append([t,bars[0][1],max(b[2] for b in bars),min(b[3] for b in bars),bars[-1][4],sum(b[5] for b in bars)])
    for tf in ("15m","1h","4h","1d"):
        values=series[tf]
        assert all(w[0]-v[0]==dur[tf] for v,w in zip(values,values[1:]))
        snapshots[sym,tf]=[normalize_kline_bar(KlineBar(seq=1,ts_open=t,open=o,high=h,low=l,close=c,volume=v,closed=True)) for t,o,h,l,c,v in values]
        index[sym,tf]=[b.ts_open+dur[tf] for b in snapshots[sym,tf]]
lock=threading.Lock()
calls=Counter();timings=[]; outcomes=Counter();hash_out=hashlib.sha256()
probes=Counter()
read_delay=0
now=start
r.time=SimpleNamespace(time=lambda:now/1000)
r.entry_trace.clock=lambda:now/1000
def raw(sym,tf,n,source):
    assert source=="okx"
    if read_delay: time.sleep(read_delay)
    with lock: calls["fetch_raw"]+=1
    i=bisect.bisect_right(index[sym,tf],now)
    return snapshots[sym,tf][max(0,i-n):i][::-1]
fetch=r.pa_headless_run.fetch_frame
def counted(*args,**kwargs):
    with lock: calls["fetch_frame"]+=1
    return fetch(*args,**kwargs)
r.pa_headless_run.fetch_raw=raw
r.pa_headless_run.fetch_frame=counted
routes=(dict(timeframe="4h",early_timeframe="1h",stance="均衡"),dict(timeframe="1h",early_timeframe="15m",stance="均衡"))
r.run_pair(pool,*routes)
calls.clear()
read_delay=.05 if a.timing else 0
ticks=[end-15*m]*5 if a.timing else range(start,end,15*m)
for i,now in enumerate(ticks):
    t=time.perf_counter()
    rows=r.run_pair(pool,*routes)
    timings.append(time.perf_counter()-t)
    for route in rows:
        assert len(route)==8
        for d in route:
            assert d["outcome"]!="error", (now,d)
            d.pop("elapsed_s")
            context=d.pop("macro_context",None)
            probe=d.pop("macro_probe",None)
            if probe:
                probes[probe["status"]]+=1
                if probe.get("downstream_outcome")=="trade":
                    probes["downstream_trade"]+=1
            outcomes[d["outcome"]]+=1
            hash_out.update(json.dumps([now,d],sort_keys=True).encode())
    if i%480==0: print(i,flush=True)
result=dict(start_ms=start,end_ms=end,batches=len(ticks),outcomes=dict(outcomes),outputs_sha256=hash_out.hexdigest(),
            injected_delay=read_delay,calls=dict(calls),probe_counts=dict(probes),median_s_per_batch=statistics.median(timings),
            timings_s=timings if a.timing else None,source_sha256=files,
            runner_sha256=hashlib.sha256((repo/"pa_rules_run.py").read_bytes()).hexdigest())
out.write_text(json.dumps(result,indent=2))
print(json.dumps(result))
