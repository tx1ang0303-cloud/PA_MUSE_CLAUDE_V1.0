"""Offline study on 60 public SOXL daily trade archives, Oct 7–Dec 5 2026.
Use python -m research.soxl_trend_replay PRIOR_NPZ RECENT_NPZ --out results.json
Needs numpy and time zone data. NPZ sec has int cents in low/high/last order.
Only nonzero activity matters to detect, so the first traded second's last
price substitutes for open and number of active seconds for volume. Neither
enters the pattern comparisons. Calendar is specific to this study.
"""
import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import json

import numpy as np
from .soxl_trend import detect, MODEL

START = datetime(2026,10,7,tzinfo=timezone(timedelta(hours=8)))
T = int(START.timestamp())
ET = ZoneInfo("America/New_York")


def load(dirs):
    parts, meta = [], []
    for i in range(60):
        day = (START+timedelta(days=i)).strftime('%Y-%m-%d')
        files = [d / (day+'.npz') for d in dirs if (d/(day+'.npz')).is_file()]
        if len(files) != 1:
            raise ValueError(day)
        with np.load(files[0], allow_pickle=False) as z:
            m = json.loads(str(z['meta']))
            x = z['sec']
        if (x.shape != (86400,3) or x.dtype.kind != 'i'
            or np.any((x[:,0] < 0) | (x[:,0] > x[:,2]) | (x[:,2] > x[:,1])
                      | ((x[:,0]==0) & (x[:,1]!=0)))
            or m['gaps'] or m['file'] != f'SOXL-USDT-SWAP-trades-{day}.zip'
            or (meta and meta[-1]['last_id'] + 1 != m['first_id'])
            or m['rows'] != m['last_id']-m['first_id']+1
            or np.count_nonzero(x[:,0]) != m['traded_seconds']):
            raise ValueError(day)
        parts.append(x)
        meta.append(m)
    return np.concatenate(parts),meta


def bars(x, step, offset=0):
    v=x.reshape(-1,step,3)
    live=v[:,:,0]>0
    idx=np.arange(len(live))
    op=v[idx,live.argmax(axis=1),2]
    high=v[:,:,1].max(axis=1)
    low=np.min(v[:,:,0],where=live,axis=1,initial=np.iinfo(x.dtype).max)
    close=v[idx,step-1-live[:,::-1].argmax(axis=1),2]
    return np.column_stack(((idx*step+T+offset)*1000,op,high,low,close,live.sum(axis=1))).tolist()


def candidates(x, period):
    five, quarter = bars(x,300),bars(x,900)
    result, n = [],0
    for t in range(20*900,len(x),300):
        et=datetime.fromtimestamp(T+t,ET)
        if et.weekday()>=5 or et.date()<START.date() or et.strftime('%m-%d')=='11-26':
            continue
        end=780 if et.strftime('%m-%d')=='11-27' else 960
        if not 585<=et.hour*60+et.minute<end-60:
            continue
        i,j=t//300,t//900
        micro=bars(x[t-2*period:t],period,t-2*period)
        n+=1
        r=detect(five[i-3:i],quarter[j-20:j],micro,asof_ms=(T+t)*1000,confirm_seconds=period)
        if r:
            result.append(dict(r,t=t,et=et.isoformat(),month='first30' if et.month==10 or (et.month==11 and et.day<6) else 'last30'))
    return n,result


def path(x,c,delay):
    """One simulated market entry after latency. Await a print for at most
    30s. Cancel if stop or target was touched before order submission.
    Use unfavorable print in entry second, stop at worst print, passive
    target on one-tick through after fill second. Stop first on ties.
    Time exit after 30 minutes at last print. No overnight exposure.
    """
    t=c['t']
    s=1 if c['side']=='long' else -1
    stop=s*c['stop_ticks']
    target=s*c['target_ticks']
    def limits(v):
        l,h,cl=map(int,v)
        return (l,h,cl) if s==1 else (-h,-l,-cl)
    for i in range(t,t+delay+30):
        lo,hi,cl=limits(x[i])
        if not cl:
            continue
        if i>=t+delay:
            fill,entry=i,hi
            break
        if lo<=stop or hi>=target:
            return {'state':'invalid_before_entry','free':i+1}
    else:
        return {'state':'no_print','free':t+delay+30}
    latest=entry
    for i in range(fill,fill+1800):
        lo,hi,cl=limits(x[i])
        if not cl:
            continue
        latest=cl
        if not stop<entry<target:
            if i==fill:
                continue
            reason,exit_price='entry_outside',lo
            break
        if lo<=stop:
            exit_price=lo
            reason='stop'
            break
        if i>fill and hi>target:
            exit_price=target
            reason='target'
            break
    else:
        reason,exit_price='time',latest
    return dict(state='filled',fill=fill,free=i+1,entry=entry*s,exit=exit_price*s,
                reason=reason,gross_bp=(exit_price-entry)*10000/abs(entry))


def account(x,rows,delay):
    trace=[]
    free=0
    for r in rows:
        if r['t']<free:
            v=dict(state='busy')
        else:
            v=path(x,r,delay)
            free=v['free']
        trace.append(dict(r,**v))
    return trace


def stats(xs):
    ys=[x for x in xs if x['state']=='filled']
    vals=[x['gross_bp'] for x in ys]
    return dict(n_signal=len(xs),states=dict(Counter(x['state'] for x in xs)),
                fills=len(ys),days=len({x['et'][:10] for x in ys}),
                exits=dict(Counter(x['reason'] for x in ys)),
                bp={str(k):dict(mean=sum(vals)/len(vals)-k if vals else None,
                                wins=sum(v>k for v in vals)) for k in (0,7,10)})


def run(dirs):
    x,meta=load(dirs)
    out=dict(model=MODEL,research_only=True,sources=meta,scenarios={})
    for period in (15,60):
        n,rows=candidates(x,period)
        for delay in (5,60):
            trace=account(x,rows,delay)
            out['scenarios'][f'{period}s/{delay}s']=dict(
                evaluations=n,all=stats(trace),trace=trace,
                **{m:stats([v for v in trace if v['month']==m]) for m in ('first30','last30')})
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('dirs',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.write_text(json.dumps(run(args.dirs),indent=2),encoding='utf8')
