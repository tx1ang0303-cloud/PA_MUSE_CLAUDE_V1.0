"""One-minute causal execution and a standardised risk-budget ledger.
Pure offline: no exchange APIs, order queues, account info or live state.
"""
import os,sys
from pathlib import Path
def offline(event,args):
 if event.startswith("socket.") or event in ("subprocess.Popen","os.system","os.exec","os.posix_spawn","os.startfile"):raise RuntimeError("offline only "+event)
sys.addaudithook(offline)
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_common import *
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gzip,json,heapq,statistics,sys
import numpy as np

SCENARIOS={"base":(10,2,0),"stress":(15,5,1),"lag5":(15,5,5)}
# Same-symbol exclusion plus the core project's correlation groups.
GROUP={s:"nasdaq" for s in ("SOXL","TQQQ","NVDA","QQQ")}|{s:"btc_proxy" for s in ("MSTR","COIN")}|{s:"majors" for s in ("BTC","ETH","SOL")}
GMAX={"nasdaq":1,"btc_proxy":1,"majors":2}
ORDER={s:i for i,s in enumerate(POOL)}
class Market:
 def __init__(self,sym):
  self.sym=sym;self.a=load(sym,"1m")
  self.ts=self.a[:,0].astype(np.int64);self.active=self.a[:,5]>0
  self.gaps=self.ts[1:][np.diff(self.ts)!=M]
  self.h=load(sym,"1H");self.he=self.h[:,0]+H
  self.q=load(sym,"15m");self.qe=self.q[:,0]+Q;self.qa=atr(self.q)
  self.tick=TICKS[sym]
  self.lows={1:self.a[:,3],-1:-self.a[:,2]};self.highs={1:self.a[:,2],-1:-self.a[:,3]}
  self.mark_t=np.arange(START,END,M,dtype=np.int64)
  self.mark=self.a[np.maximum(0,np.searchsorted(self.ts,self.mark_t,side="right")-1),4]
 def ix(self,t):return int(np.searchsorted(self.ts,t))
 def context(self,t):
  i=np.searchsorted(self.he,t,side="right");j=np.searchsorted(self.qe,t,side="right")-1
  row=np.searchsorted(self.ts,t)-1
  if i<49 or j<13 or row<0:return None
  px=self.a[row,4]
  ma=(self.h[i-49:i,4].sum()+px)/50.
  return px/ma-1,self.qa[j]/px
 def gap(self,t,e):
  i=int(np.searchsorted(self.gaps,t,side="right"))
  return int(self.gaps[i]-M) if i<len(self.gaps) and self.gaps[i]-M<e else None

def empty(status,free):return {"status":status,"free":int(free),"filled":False}

def path(p,m,period_end,mode,scenario):
 fee_bp,slip_bp,lag=SCENARIOS[scenario];fee=fee_bp/10000.;slip=slip_bp/10000.
 s=p["sign"];e=p["entry"];sl=p["sl"];tp=p["tp"];t=p["t"];tick=m.tick
 risk=s*(e-sl);assert risk>0 and s*(tp-e)>0
 # Both markets use same hours for the restricted-session comparator.
 flat=session(t) if mode=="rth" else None
 if mode=="rth" and flat is None:return empty("session",t)
 cut=min(period_end,p["deadline"],flat-45*M if flat else period_end)
 if cut<=t:return empty("expired",t)
 ready=t+lag*M
 i,j=m.ix(t),m.ix(min(cut,ready))
 a=m.a
 lo,hi=m.lows[s],m.highs[s]
 ee,ss,tt=s*e,s*sl,s*tp
 if i>=len(a) or m.ts[i]!=t:return empty("missing_signal_minute",t+M)
 live=m.active
 if j>i:
  eligible=live[i:j]
  invalid=(lo[i:j]<=ss)|(hi[i:j]>=tt)
  touched=(hi[i:j]>=ee) if p["mode"]=="trigger" else (lo[i:j]<=ee) if p["mode"]=="limit" else np.zeros(j-i,dtype=bool)
  if np.any(eligible&(invalid|touched)):return empty("missed_during_delay",min(ready,cut))
 if ready>=cut:return empty("expired_delay",cut)
 k0,k1=m.ix(ready),m.ix(cut)
 if k0>=k1:return empty("no_data",cut)
 if p["mode"]=="market":
  hits=np.flatnonzero(live[k0:k1])
  if not len(hits):return empty("data_gap",cut) if m.gap(t,cut) is not None else empty("no_print",cut)
  k=k0+int(hits[0]);fill=float(a[k,1])*(1+s*slip)
  # Gap outside stop/target or excessive chase: do not enter the market.
  if s*fill<=ss or s*fill>=tt or s*(fill-e)>.3*risk:return empty("market_price_invalid",int(m.ts[k])+M)
 elif p["mode"] in ("trigger","limit"):
  # Strict trade-through for resting range limits, with no optimistic price improvement.
  f=(hi[k0:k1]>=ee) if p["mode"]=="trigger" else (lo[k0:k1]<=ee-tick+1e-10)
  invalid=(lo[k0:k1]<=ss)|(hi[k0:k1]>=tt)
  event=np.flatnonzero(live[k0:k1]&(f|invalid))
  if not len(event):return empty("data_gap",cut) if m.gap(t,cut) is not None else empty("expired",cut)
  k=k0+int(event[0])
  if not f[k-k0]:
   free=int(m.ts[k])+M
   return empty("data_gap",free) if m.gap(t,free) is not None else empty("invalidated",free)
  op=s*a[k,1]
  if p["mode"]=="trigger":
   if op<=ss:return empty("open_beyond_stop",int(m.ts[k])+M)
   raw=max(ee,op)*s;fill=float(raw)*(1+s*slip)
   if s*fill>=tt or s*(fill-e)>.3*risk:return empty("trigger_chase",int(m.ts[k])+M)
  else:fill=e
 else:raise ValueError(p["mode"])
 fill_t=int(m.ts[k])
 # Missing minutes before the fill prevent reliable inference of order state.
 gap=m.gap(t,fill_t+M)
 if gap is not None:return empty("data_gap",gap+M)
 # If the fill occurs, future exit uses only tape after admission. A TP on the
 # fill bar is deliberately not credited; same-minute stop wins ambiguity.
 end=min(period_end,flat or period_end,fill_t+p["maxhold"] if p["maxhold"] else period_end)
 j=min(len(a),m.ix(end));j=max(k+1,j)
 isstop=live[k:j]&(lo[k:j]<=ss+1e-10)
 istp=live[k:j]&(hi[k:j]>=tt+tick-1e-10)
 istp[0]=False
 hits=np.flatnonzero(isstop|istp)
 if len(hits):
  x=int(hits[0]);n=k+x
  if isstop[x]:
   price=min(ss,s*a[n,1])*s
   price*=1-s*slip;why="sl"
  else:price=tp;why="tp"
  free=int(m.ts[n])+M
 else:
  n=j-1
  # At session/window/time end value exits at the last 1m close, with
  # adverse slippage even if no observed trade exactly at that instant.
  price=float(a[n,4])*(1-s*slip);free=min(end,int(m.ts[n])+M);why="time"
 gap=m.gap(t,free)
 if gap is not None:return empty("data_gap",gap+M)
 gross=s*(price-fill);cost=fee*fill
 # A portfolio's risk denominator includes round-trip costs and assumed
 # slippage in sizing; published R is relative to originally planned price R.
 return {"status":"filled","reason":why,"filled":True,"fill_t":fill_t,"exit_t":int(m.ts[n]),"free":int(free),
         "fill":float(fill),"exit":float(price),"gross_unit":float(gross),"fee_unit":float(cost),
         "net_unit":float(gross-cost),"R":float((gross-cost)/risk)}

def veto(p,m):
 # Approximation of current formal prefilter/execution guard using only
 # known last close, 1h SMA50 and prior 15m true ranges.
 ctx=m.context(p["t"])
 if ctx is None:return "context_missing"
 tr,ar=ctx
 if ar<.0015:return "atr"
 if p["variant"] in ("A_proxy","B_proxy","C","D") and p["sign"]*tr<-.005:return "ma50"
 return None

def drawdown_curve(trades,markets,start,end):
 times=np.arange(start,end+M,M,dtype=np.int64)
 z=np.zeros(len(times));u=np.zeros(len(times))
 for r in trades:
  begin=int((r["fill_t"]+M-start)//M);finish=int((r["free"]-start)//M)
  begin=max(0,begin);finish=min(len(times)-1,max(begin,finish))
  z[finish]+=r["net"]
  if finish>begin:
   market=markets[r["sym"]]
   mc=market.mark[int((start-START)//M)+begin-1:int((start-START)//M)+finish-1]
   assert len(mc)==finish-begin,(len(mc),finish,begin)
   u[begin:finish]+=r["qty"]*(r["sign"]*(mc-r["fill"])-r["fee_unit"])
 cash=500+np.cumsum(z);eq=cash+u
 peak=np.maximum.accumulate(eq)
 dd=np.max((peak-eq)/peak)*100
 # Return one daily mark, including beginning/end for reconstructible curves.
 select=np.unique(np.r_[0,np.arange(1440,len(times),1440),len(times)-1])
 return float(dd),[[int(times[i]),float(eq[i])] for i in select]

def ledger(plans,markets,start,end,mode,scenario,cache=None):
 # No decision can depend on future exit: a candidate reserves budget even
 # if its subsequent order expires. Future P&L is booked only when time passes.
 fee,slip,lag=SCENARIOS[scenario]
 plans=sorted((p for p in plans if start<=p["t"]<end),key=lambda x:(x["t"],x["route"]!="4H",ORDER[x["sym"]]))
 reasons=Counter();records=[];busy={};queue=[];realized=500.;daily=defaultdict(float);losses=defaultdict(list)
 serial=0;max_busy=0;max_risk=0
 def day(t):return (t+8*H)//D
 def release(t):
  nonlocal realized
  while queue and queue[0][0]<=t:
   when,_,r=heapq.heappop(queue)
   if busy.get(r["sym"]) is not r:continue
   busy.pop(r["sym"])
   if r["filled"]:
    realized+=r["net"];daily[day(when)]+=r["net"]
    if r["net"]<0:losses[r["sym"]].append(when)
 for p in plans:
  t=p["t"];s=p["sym"];m=markets[s]
  release(t)
  if mode=="rth" and session(t) is None:reasons["session"]+=1;continue
  if s in busy:reasons["busy"]+=1;continue
  if len(busy)>=5:reasons["portfolio_full"]+=1;continue
  g=GROUP.get(s)
  if g and sum(GROUP.get(other)==g for other in busy)>=GMAX[g]:reasons["correlation"]+=1;continue
  if sum(v>=t-2*H for v in losses[s])>=2:reasons["cooldown"]+=1;continue
  reason=veto(p,m)
  if reason:reasons[reason]+=1;continue
  quota=min(1000,max(250,realized));full=.01*quota
  openrisk=sum(r["reserved"] for r in busy.values())
  room=.03*quota-max(0,-daily[day(t)])-openrisk
  if room+1e-9<min(1,full):reasons["daily_risk"]+=1;continue
  budget=min(full,room);risk=abs(p["entry"]-p["sl"])
  unitrisk=risk+p["entry"]*(fee+2*slip)/10000
  used=sum(r["margin"] for r in busy.values())
  # 20x is a cap, not a live estimate; actual venue leverage and account free margin
  # were not exported. This gives identical conservative risk budgets across arms.
  cap=min(200.,quota-used,.95*max(0,realized-used))
  qty=math.floor(min(budget/unitrisk,max(0,cap)*20/p["entry"])/UNITS[s]+1e-9)*UNITS[s]
  if qty<=0:reasons["minlot_or_margin"]+=1;continue
  key=(id(p),mode,scenario)
  r0=None if cache is None else cache.get(key)
  if r0 is None:
   r0=path(p,m,END,mode,scenario)
   if cache is not None:cache[key]=r0
  if r0["free"]>end:r0=path(p,m,end,mode,scenario)
  if r0["status"]=="session":raise AssertionError("session passing gate")
  r=dict(p,**r0,qty=qty,reserved=qty*unitrisk,margin=qty*p["entry"]/20,risk_target=budget)
  if r["filled"]:
   r["net"]=qty*r["net_unit"];r["gross"]=qty*r["gross_unit"];r["fee"]=qty*r["fee_unit"]
  reasons[r["status"]]+=1;records.append(r)
  busy[s]=r;serial+=1;heapq.heappush(queue,(r["free"],serial,r))
  max_busy=max(max_busy,len(busy));max_risk=max(max_risk,openrisk+r["reserved"])
 release(end+M)
 assert not busy
 trades=sorted((r for r in records if r["filled"]),key=lambda r:r["free"])
 net=sum(r["net"] for r in trades);assert abs(realized-500-net)<1e-6
 profit=sum(r["net"] for r in trades if r["net"]>0);loss=-sum(r["net"] for r in trades if r["net"]<0)
 mdd,curve=drawdown_curve(trades,markets,start,end)
 nets=[r["R"] for r in trades]
 n=len(trades)
 # Date-block diagnostics for concentrated outcomes; no IID significance claim.
 dailyr=defaultdict(float);by=defaultdict(list)
 for r in trades:dailyr[day(r["free"])]+=r["R"];by[r["sym"]].append(r)
 per={}
 for s,rs in by.items():
  per[s]=dict(n=len(rs),wins=sum(r["net"]>0 for r in rs),net=sum(r["net"] for r in rs),mean_R=sum(r["R"] for r in rs)/len(rs))
 return dict(plans=len(plans),accepted=len(records),n=n,wins=sum(r["net"]>0 for r in trades),net=net,return_pct=net/5,
             gross=sum(r["gross"] for r in trades),fee=sum(r["fee"] for r in trades),mean_R=sum(nets)/n if n else None,
             pf=profit/loss if loss else None,mdd_pct=mdd,positive_days=sum(v>0 for v in dailyr.values()),
             trading_days=len(dailyr),mean_hold_min=sum((r["free"]-r["fill_t"])/M for r in trades)/n if n else None,
             long=sum(r["sign"]==1 for r in trades),short=sum(r["sign"]==-1 for r in trades),
             unknowns=reasons["data_gap"],peak_busy=max_busy,peak_reserved=max_risk,counts=dict(reasons),by_symbol=per,
             daily=curve,daily_R=sorted(dailyr.items())),trades

def run():
 markets={s:Market(s) for s in POOL}
 allplans={v:[] for v in STRATEGIES};signals={}
 for s in POOL:
  q=json.loads(gzip.decompress((ROOT/"signals_proxy"/(s+".json.gz")).read_bytes()));signals[s]={k:v for k,v in q.items() if k!="plans"}
  for v in STRATEGIES:allplans[v].extend(q["plans"][v])
 results=[];traces=[];cache={}
 for typ,syms in (("crypto",COINS),("stock",STOCKS)):
  for v in STRATEGIES:
   plans=[p for p in allplans[v] if p["sym"] in syms]
   for label,(start,end) in PERIODS.items():
    for mode in ("all","rth"):
     for sc in ("base","stress"):
      # Long-window secondary is standard cost, primary/stress both on common
      # and chronological groups; lag5 only common to avoid redundant output.
      if (label=="extended" and sc!="base") or (sc=="lag5" and label!="common"):continue
      d,tr=ledger(plans,markets,start,end,mode,sc,cache)
      row=dict(market=typ,variant=v,period=label,session=mode,scenario=sc,**d);results.append(row)
      if label=="common" and sc in ("base","stress"):
       traces.extend(dict(r,market=typ,variant=v,session=mode,scenario=sc) for r in tr)
      if label=="common" and sc=="base":print(typ,v,mode,d["plans"],d["n"],round(d["net"],2),d["mean_R"],round(d["mdd_pct"],2),flush=True)
  # Per-symbol controlled replay, separate 500-USDT ledgers for both sessions.
 for sym in POOL:
  typ="stock" if sym in STOCKS else "crypto"
  for v in STRATEGIES:
   plans=[p for p in allplans[v] if p["sym"]==sym]
   for mode in ("all","rth"):
    d,tr=ledger(plans,markets,COMMON,END,mode,"base",cache)
    results.append(dict(market=typ,symbol=sym,variant=v,period="common",session=mode,scenario="base",**d))
 result={"source_ref":"8706b1f5ac9697b11c997fa801010294f3f1f75a","periods":PERIODS,"signals":signals,
         "results":results}
 (ROOT/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
 (ROOT/"fills.json.gz").write_bytes(gzip.compress(json.dumps(traces,allow_nan=False).encode(),mtime=0))
if __name__=="__main__":run()
