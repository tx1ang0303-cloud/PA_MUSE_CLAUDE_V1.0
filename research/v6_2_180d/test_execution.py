import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from simulation import *
class Fake:
 def __init__(self,bars):
  self.ts=np.arange(START,START+len(bars)*M,M,dtype=np.int64)
  self.a=np.column_stack((self.ts,np.array(bars,float)))
  self.active=self.a[:,5]>0;self.gaps=np.array([],dtype=np.int64);self.tick=.01
  self.lows={1:self.a[:,3],-1:-self.a[:,2]};self.highs={1:self.a[:,2],-1:-self.a[:,3]}
 def ix(self,t):return int(np.searchsorted(self.ts,t))
 def gap(self,t,e):return None
def plan(mode="trigger",sign=1):
 return dict(t=START,deadline=START+3*M,entry=100.,sl=99. if sign==1 else 101.,tp=102. if sign==1 else 98.,sign=sign,mode=mode,maxhold=5*M)
def run(p,bar,scenario="base"):return path(p,Fake(bar),START+len(bar)*M,"all",scenario)
# At first bar both order entry and stop touched: stop is conservative.
r=run(plan(),[(99.80,100.10,98.90,99.5,1),(100,103,99.5,102,1),(100,103,99.5,102,1)])
assert r["filled"] and r["reason"]=="sl",r
# Without stop, target on same fill minute is not credited.
r=run(plan(),[(99.9,103,99.5,102,1),(101,101.5,100.5,101,1),(101,102.5,100.5,102,1)])
assert r["filled"] and r["reason"]=="tp" and r["exit_t"]==START+2*M,r
# A limit resting at 100 doesn't fill on exact touch, but does on a one-tick through.
r=run(plan("limit"),[(100.5,101,100,100.5,1),(100.5,101,99.98,100.5,1),(101,102.5,100,102,1)])
assert r["filled"] and r["fill_t"]==START+M,r
# Quotes touched during stress delay are excluded.
r=run(plan(),[(99.9,100.05,99.5,100.01,1),(100,101,99.5,100.5,1),(101,103,99.5,102,1)],"stress")
assert r["status"]=="missed_during_delay",r
# Mirror short case.
r=run(plan("trigger",-1),[(100.2,101.2,99.9,100.5,1),(100,100.2,97.5,98,1),(98,98.1,97.5,98,1)])
assert r["filled"] and r["reason"]=="sl",r
# Market entry with a gap adverse to plan must not chase.
r=run(plan("market"),[(100.8,101.0,100.5,100.9,1),(100.9,102.5,100.8,101,1),(101,102.5,100.9,102,1)])
assert r["status"]=="market_price_invalid",r
print("6 execution cases passed")
