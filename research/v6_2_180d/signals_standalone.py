"""Standalone offline price-array research. No imports or calls into the live engine."""
import os,sys
from pathlib import Path
def offline(event,args):
 if event.startswith("socket.") or event in ("subprocess.Popen","os.system","os.exec","os.posix_spawn","os.startfile"):
  raise RuntimeError("offline only "+event)
sys.addaudithook(offline)
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_common import *
from collections import Counter
import json,gzip
def tight_pivot(b,i):
 # i is the just-completed 5m bar; pivot at i-2 is now known.
 if i<4:return None
 j=i-2
 if np.any(b[i-4:i+1,5]<=0):return None
 hi,lo=b[j,2:4];neigh=b[[j-2,j-1,j+1,j+2]]
 h=hi>neigh[:,2].max();l=lo<neigh[:,3].min()
 if h==l:return None
 return (1,float(hi)) if h else (-1,float(lo))

def orient(row,sign):
 _,o,h,l,c,v=row
 return (h,l,c) if sign==1 else (-l,-h,-c)

def trend_plan(sym,t,variant,sign,ref,stop):
 tick=TICKS[sym];risk=sign*(ref-stop)
 if risk<=0 or risk/ref<.005-1e-12 or risk/ref>.03:return None
 target=ceil_tick(ref+2*risk,tick) if sign==1 else floor_tick(ref-2*risk,tick)
 if target<=0:return None
 return dict(sym=sym,variant=variant,route="5m+1m",t=int(t),deadline=int(t+5*M),
     mode="market",sign=sign,entry=float(ref),sl=float(stop),tp=float(target),maxhold=120*M)

def range_plan(sym,t,side,low,high):
 tick=TICKS[sym];width=high-low
 if side==1:
  e=ceil_tick(low+.08*width,tick);sl=floor_tick(low-.20*width,tick);tp=floor_tick(high-.15*width,tick)
 else:
  e=floor_tick(high-.08*width,tick);sl=ceil_tick(high+.20*width,tick);tp=ceil_tick(low+.15*width,tick)
 risk=side*(e-sl);reward=side*(tp-e)
 # Cost/stop ≤20% of R; net reward/risk ≥1 at assumed 10bp round trip.
 if min(e,sl,tp)<=0 or risk<=0 or not .005-1e-12<=risk/e<=.03 or reward<=risk+2*.001*e:return None
 return dict(sym=sym,variant="E",route="5m-range+1m",t=int(t),deadline=int(t+5*M),
     mode="limit",sign=side,entry=e,sl=sl,tp=tp,maxhold=120*M)

def micro(sym,raw,begin):
 one,five,q=raw["1m"],raw["5m"],raw["15m"]
 one_ts=one[:,0].astype(np.int64);q_ends=q[:,0]+Q
 qclose=q[:,4];ma5,ma20=rolling_mean(qclose,5),rolling_mean(qclose,20)
 dif=ema(qclose,12)-ema(qclose,26);dea=ema(dif,9)
 qma=np.sign(ma5-ma20);qmacd=np.where((dif>0)&(dif>dea),1,np.where((dif<0)&(dif<dea),-1,0))
 ranges=[];active=None;five_atr=atr(five);tick=TICKS[sym]
 plans={"C":[],"D":[],"E":[]};counts=Counter()
 for i,b in enumerate(five):
  t=int(b[0])+F
  if t>=END:break
  if active and (b[4]<active[0]-tick or b[4]>active[1]+tick):
   active=None;ranges=[]
  pivot=tight_pivot(five,i)
  if pivot and not active:
   if ranges and ranges[-1][0]==pivot[0]:
    if pivot[0]*(pivot[1]-ranges[-1][1])>0:ranges[-1]=pivot
   else:ranges=(ranges+[pivot])[-4:]
   if len(ranges)==4:
    hi=[v for s,v in ranges if s==1];lo=[v for s,v in ranges if s==-1]
    if len(hi)==len(lo)==2:
     low,high=min(lo),max(hi);w=high-low
     if w>0 and max(hi)-min(hi)<=.25*w and max(lo)-min(lo)<=.25*w and w>=2*five_atr[i] and low<=b[4]<=high:
      active=(low,high);counts["range_formed"]+=1
  if t<begin or i<1:continue
  qi=int(np.searchsorted(q_ends,t,side="right"))-1
  if qi<25 or q_ends[qi]>t:continue
  start=int(np.searchsorted(one_ts,t))
  if start+5>len(one) or one_ts[start]!=t or one_ts[start+4]!=t+4*M:
   counts["missing_micro_window"]+=1;continue
  # No data beyond this bar is used until each minute endpoint is reached.
  w=one[start:start+5]
  prior=five[i-1]
  setup={}
  if prior[5]>0 and b[5]>0:
   for name,ds in (("C",qma[qi]),("D",qmacd[qi])):
    counts[name+"_windows"]+=1
    if not np.isfinite(ds) or ds==0:continue
    sign=int(ds)
    _,low,close=orient(prior,sign);_,test,retreat=orient(b,sign)
    if not(test<=low<retreat<close):continue
    # signed stop is test - tick; convert back to actual price.
    sl=floor_tick(test-tick,tick) if sign==1 else ceil_tick(-test+tick,tick)
    setup[name]=(sign,sl,retreat)
  neutral=False
  if qi>=2 and np.all(q[qi-2:qi+1,5]>0):
   last=q[qi-2:qi+1]
   neutral=not((np.all(np.diff(last[:,2])>0) and np.all(np.diff(last[:,3])>0)) or
               (np.all(np.diff(last[:,2])<0) and np.all(np.diff(last[:,3])<0)))
  rdone=False
  for k in range(5):
   end=t+(k+1)*M
   if end>=END:break
   cur=w[k]
   for name,(sign,sl,retreat) in list(setup.items()):
    # Invalidation before confirmation includes all closed minutes since t.
    lo=orient(cur,sign)[1]
    if lo<=sign*sl:
     setup.pop(name);continue
    if k<1 or cur[5]<=0 or w[k-1,5]<=0:continue
    prev_hi=orient(w[k-1],sign)[0];ref=cur[4]
    if sign*ref<=max(retreat,prev_hi):continue
    # Freeze first valid signal; don't hunt later for a better price.
    p=trend_plan(sym,end,name,sign,ref,sl)
    counts[name+"_confirmed"]+=1
    if p:plans[name].append(p)
    else:counts[name+"_fee_or_stop"]+=1
    setup.pop(name)
   if active and neutral and not rdone and k>=1 and cur[5]>0 and w[k-1,5]>0:
    low,high=active;width=high-low;prev=w[k-1]
    if min(cur[3],prev[3])<=low-.2*width or max(cur[2],prev[2])>=high+.2*width:continue
    hits=[]
    if prev[3]<=low+.15*width and cur[4]>prev[2] and cur[4]>low+.08*width and cur[4]<high-.15*width:
     hits.append(1)
    if prev[2]>=high-.15*width and cur[4]<prev[3] and cur[4]<high-.08*width and cur[4]>low+.15*width:
     hits.append(-1)
    if len(hits)==1:
     rdone=True;counts["E_confirmed"]+=1
     p=range_plan(sym,end,hits[0],low,high)
     if p:plans["E"].append(p)
     else:counts["E_fee_or_stop"]+=1
 return plans,counts


def gates(raw,t,side):
    # Compare both macro filters against the same C entry method.
    # These are not the production A/B signal engines.
    d=raw["1D"];h=raw["4H"]
    j=int(np.searchsorted(d[:,0]+D,t,side="right"));i=int(np.searchsorted(h[:,0]+4*H,t,side="right"))
    if j<23 or i<23:return None,None
    x=h[i-23:i,4]
    day=side*(d[j-5:j,4].mean()-d[j-20:j,4].mean())>0
    a,b,c=[x[-n:].mean() for n in (5,10,20)]
    prev=x[:20].mean()
    four=side*(a-b)>0 and side*(b-c)>0 and side*(c-prev)>0
    return bool(four),bool(day)
def execute():
 out=ROOT/"signals_proxy";out.mkdir(exist_ok=True)
 for sym in POOL:
  raw={tf:load(sym,tf) for tf in TF}
  begin=first_for(sym,raw["1m"])
  plans,counts=micro(sym,raw,begin)
  plans["A_proxy"]=[];plans["B_proxy"]=[]
  for row in plans["C"]:
   h4,d=gates(raw,row["t"],row["sign"])
   if d and h4:plans["A_proxy"].append(dict(row,variant="A_proxy"))
   if d:plans["B_proxy"].append(dict(row,variant="B_proxy"))
  result={"sym":sym,"begin":begin,"end":END,"counts":dict(counts),"plans":plans}
  (out/(sym+".json.gz")).write_bytes(gzip.compress(json.dumps(result,ensure_ascii=False,allow_nan=False).encode(),mtime=0))
  print(sym,{k:len(v) for k,v in plans.items()},dict(counts),flush=True)
if __name__=="__main__":execute()
