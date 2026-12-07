"""Coin 15m direction + 5m two-bar pullback/breakout proxy, 5m public data only.
No 1m/15s reconstruction or order API. Uses identical account simulator.
"""
import argparse,json,gzip,sys,math,hashlib
from pathlib import Path
from decimal import Decimal
from functools import lru_cache
from collections import defaultdict,Counter
from base_engine import UNITS,run
M=60000; S=5*M; Q=15*M; D=24*60*M
END=1796570100000; START=END-30*D
TICKS={'ETH':0.01,'LINK':0.001,'BTC':0.1,'SOL':0.01,'XRP':0.0001,'AVAX':0.001,'DOGE':.00001,'BNB':.01}
p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
def read_market():
    rows={}
    hashes=json.loads((a.data/'sha256.json').read_text())
    for sym in UNITS:
        z=(a.data/(sym+'.json.gz')).read_bytes()
        assert hashlib.sha256(z).hexdigest()==hashes[sym]
        raw={k.lower():v for k,v in json.loads(gzip.decompress(z)).items()}['5m']
        assert all(v[0]-u[0]==S for u,v in zip(raw,raw[1:]))
        assert raw[-1][0]+S==END
        assert len(raw)>=30*288+200
        rows[sym]={v[0]:v[1:] for v in raw}
    return rows,hashes
def detect(sym,t,series):
    # Only complete 5m bars and complete 15m closes.
    q=t//Q*Q
    closes=[series[q-i*Q-S][3] for i in range(20)]
    delt=4*sum(closes[:5])-sum(closes)
    if delt==0:return None
    sign=1 if delt>0 else -1
    tick=Decimal(str(TICKS[sym]))
    def grid(x):
        v=Decimal(str(x))/tick
        assert v==v.to_integral_value(),(sym,x,tick)
        return int(v)
    def signed(bar):
        _,h,l,c,v=bar
        if v<=0:return None
        h,l,c=map(grid,(h,l,c))
        return (h,l,c) if sign>0 else (-l,-h,-c)
    f,s=signed(series[t-2*S]),signed(series[t-S])
    if f is None or s is None:return None
    high,low,close=f
    sh,test,retreat=s
    if not(test<=low<retreat<close):return None
    e,sl=sh+1,test-1
    if e>=high or e<=sl:return None # already breakout or no protective distance
    def px(v):return float(Decimal(sign*v)*tick)
    dist=(e-sl)/abs(e)
    # Plan is frozen at t. No outcome within the next bar influences it.
    return dict(sym=sym,tf='5m',tier='确认',sign=sign,entry=px(e),sl=px(sl),tp=px(e+3*(e-sl)),
               plan_ts=t,deadline=t+3*S,stop_fraction=dist)
def main():
    rows,hashes=read_market()
    arm={name:defaultdict(list) for name in ('1pct','cost_15pct')}
    counts=Counter();by=defaultdict(Counter)
    for sym,series in rows.items():
        for t in range(START,END,S):
            q=detect(sym,t,series)
            counts['evaluation']+=1
            if q is None:continue
            counts['structure']+=1
            for name,threshold in (('1pct',.01),('cost_15pct',.001/.15)):
                if q['stop_fraction']+1e-12>=threshold:
                    arm[name][t].append(q);by[name][sym]+=1
    market={s:{t:b[:4] for t,b in rs.items()} for s,rs in rows.items()}
    periods=[('30d',START,END),('pre23d',START,END-7*D),('last7d',END-7*D,END)]
    out=[]
    for name,at in arm.items():
        for label,start,end in periods:
            for fee in (10,15):
                for delay in (0,5):
                    paths=[run(at,market,start,end,S,fee,order=o,delay=delay) for o in ('ohlc','olhc')]
                    for r in paths:
                        out.append(dict(period=label,variant=name,offers=sum(len(v) for t,v in at.items() if start<=t<end),
                                        **r['summary'],records=r['records'],daily=r['daily']))
    a.out.write_text(json.dumps(dict(data_sha256=hashes,counts=counts,by_symbol=by,results=out),
                                indent=2,allow_nan=False),encoding='utf8')
    print(counts,by)
    for r in out:
        if r['fee_bp']==10 and r['order']=='ohlc':
            print(r['period'],r['variant'],r['delay'],r['offers'],r['closed'],round(r['net_r'],2),round(r['terminal_return_pct'],2))
if __name__=='__main__':main()
