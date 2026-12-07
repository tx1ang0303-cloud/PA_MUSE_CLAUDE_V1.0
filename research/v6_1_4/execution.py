"""Offline SOXL execution study. Requires Python 3.10+ and numpy.
Run python execution.py PATH_TO_SECOND_NPZ [CANDIDATE_DIRECTORY].
All *_s fields count seconds from midnight Asia/Shanghai on the first date.
The signal timestamp is the first second AFTER the confirming bar closes.
Prices are integer cents. Outputs contain full decision and outcome traces.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
import csv
import gzip
import hashlib
import json
import sys
import numpy as np

START = datetime(2026,11,6,tzinfo=timezone(timedelta(hours=8)))
from zoneinfo import ZoneInfo
ET = ZoneInfo("America/New_York")
DAY = 86400
SPLIT = 23*DAY
STOP_NAMES = ('structural','two_ticks')
FEES = (0,7,10)

def load_seconds(directory):
    global START
    filenames = sorted(directory.glob("????-??-??.npz"))
    assert len(filenames)==30
    START=datetime.fromisoformat(filenames[0].stem).replace(tzinfo=timezone(timedelta(hours=8)))
    chunks, meta = [], []
    for n in range(30):
        d = START + timedelta(days=n)
        f = directory/(d.strftime('%Y-%m-%d')+'.npz')
        with np.load(f,allow_pickle=False) as z:
            a, m = z['sec'],json.loads(str(z['meta']))
        assert a.shape == (DAY,3) and a.dtype.kind in 'iu'
        assert np.all((a[:,0]>0) | (a==0).all(axis=1))
        assert np.all((a[:,0] <= a[:,2]) & (a[:,2] <= a[:,1]))
        assert int((a[:,0]>0).sum())==m['traded_seconds']
        assert m['gaps']==0 and m['rows']==m['last_id']-m['first_id']+1
        assert not meta or meta[-1]['last_id']+1==m['first_id']
        meta.append(m)
        chunks.append(a)
    return np.concatenate(chunks),meta

def session(t):
    d = (START+timedelta(seconds=t)).astimezone(ET)
    date = d.strftime('%Y-%m-%d')
    minute = d.hour*60+d.minute
    close = 780 if date=='2026-11-27' else 960
    regular = d.weekday()<5 and date!='2026-11-26' and 570<=minute<close
    return 'regular' if regular else 'outside'

def labels(c):
    t = c['signal_s']
    trend = c['trend']
    bias = ('aligned' if ((trend=='up') == (c['side']=='long')) else 'counter') if trend in ('up','down') else trend
    return dict(window='first23' if t<SPLIT else 'last7',
                session=session(t),alignment=bias,
                day=(START+timedelta(seconds=t)).strftime('%Y-%m-%d'))

def read_candidates(f):
    with f.open(newline='',encoding='utf-8-sig') as h:
        rows = list(csv.DictReader(h))
    for i,c in enumerate(rows):
        c['id'] = i
        for k in ('signal_s','entry','stop','target','signal_close'):
            c[k]=int(c[k])
        assert c['side'] in ('long','short')
        assert c['trend'] in ('up','down','neutral','unknown')
        a = 1 if c['side']=='long' else -1
        assert c['entry']>0 and (c['entry']-c['stop'])*a>0 and (c['target']-c['entry'])*a>0
        assert c['signal_s']>=0 and (i==0 or rows[i-1]['signal_s']<=c['signal_s'])
        c.update(labels(c))
    return rows

def pending(data,c,cross=1):
    """At g+3 cancel if already touched in [g, g+3] inclusive.
    During [g,g+300), target touch invalidates an unfilled plan.
    If the target touch and executable quote first occur in the same
    eligible second, assume the order filled and record the ambiguity.
    """
    g = c['signal_s']
    side = 1 if c['side']=='long' else -1
    q,tar = c['entry'],c['target']
    view = data[g:g+300]
    worst, best = (view[:,0],view[:,1]) if side>0 else (view[:,1],view[:,0])
    active = view[:,0]>0
    early = (np.arange(len(view))<=3) & ((worst-q)*side<=0)
    away = (best-tar)*side>=0
    fill = (worst-q)*side<=-cross
    hits = np.flatnonzero(active & (early | away | fill))
    if not len(hits):
        return dict(state='expired',free_s=g+300)
    i = int(hits[0])
    at = g+i
    if early[i]:
        return dict(state='early_touch',free_s=at+1)
    if fill[i]:
        return dict(state='filled',fill_s=at,ambiguous_fill=bool(away[i]))
    return dict(state='target_before_fill',free_s=at+1)

def exit_path(data,c,fill,name):
    """Stop wins a within-second tie. Ignore favorable exits in fill second.
    Expire at fill+300 at last print from [fill, fill+300).
    """
    side = 1 if c['side']=='long' else -1
    q,tar = c['entry'],c['target']
    stop = c['stop'] if name=='structural' else q-2*side
    view = data[fill:fill+300]
    worst,best = (view[:,0],view[:,1]) if side>0 else (view[:,1],view[:,0])
    active = view[:,0]>0
    sl = (worst-stop)*side<=0
    tp = (best-tar)*side>=1
    fill_sec_tp = bool(tp[0])
    tp[0] = False
    hit = np.flatnonzero(active & (sl | tp))
    tied = False
    if len(hit):
        i = int(hit[0])
        tied = bool(sl[i] and tp[i])
        if sl[i]:
            reason,p,ideal = 'stop',int(worst[i]),stop
        else:
            reason,p,ideal = 'target',tar,tar
        time,free = fill+i,fill+i+1
        last = time
    else:
        i = int(np.flatnonzero(active)[-1])
        p = ideal = int(view[i,2])
        reason,time,free,last = 'time',fill+300,fill+300,fill+i
    def bp(x):
        return (x-q)*side*10000/q
    return dict(reason=reason,stop_px=stop,price=p,ideal_price=ideal,
                exit_s=time,free_s=free,last_print_s=last,
                ignored_fill_second_target=fill_sec_tp,
                simultaneous_stop_target=tied,gross_bp=bp(p),ideal_gross_bp=bp(ideal))

def simulate(data,rows,cross=1):
    """Independent single-plan accounts for each stop, plus matched shadows.
    Signals are received at start of second. Decisions in that second
    precede price events. A price event in t releases the account at t+1,
    scheduled expirations at t release it at t. A new candidate cannot
    displace a working order or open position. No future fill influences
    which signal was admitted. Matching shadows ignore occupancy only.
    """
    free = {n:0 for n in STOP_NAMES}
    result = []
    for g,it in groupby(rows,key=lambda r:r['signal_s']):
        group = list(it)
        skip = 'incomplete_tail' if g+600>len(data) else ('conflict' if len(group)>1 else None)
        for c in group:
            sd = 1 if c['side']=='long' else -1
            if not skip and (c['signal_close'] - c['target'])*sd >= 0:
                skip='target_at_signal'
            if not skip and (c['signal_close'] - c['entry'])*sd <= 0:
                skip='quote_at_signal'
            before = {k:('busy' if g<t else (skip or 'admitted')) for k,t in free.items()}
            if skip:
                before = dict.fromkeys(STOP_NAMES,skip)
                result.append(dict(c,account=before,state=skip))
                continue
            p = pending(data,c,cross)
            out = dict(c,account=before,**p)
            for k in STOP_NAMES:
                if p['state']=='filled':
                    path = exit_path(data,c,p['fill_s'],k)
                    out[k] = path
                    end = path['free_s']
                else:
                    end = p['free_s']
                if before[k]=='admitted':
                    free[k]=end
            result.append(out)
    return result

def r(x):
    return round(float(x),6)

def rates(gross):
    a = np.array(gross)
    return {str(fee):dict(mean_bp=r(a.mean()-fee) if len(a) else None,
                          wins=int((a>fee).sum()),
                          win_fraction=r((a>fee).mean()) if len(a) else None)
            for fee in FEES}

def stats(trace,name,mode):
    if mode == 'paired':
        rows = [x for x in trace if x['state'] not in ('incomplete_tail','conflict','target_at_signal','quote_at_signal')]
    else:
        rows = [x for x in trace if x['account'][name]=='admitted']
    filled = [x for x in rows if x['state']=='filled']
    paths = [x[name] for x in filled]
    dates = set(x['day'] for x in filled)
    raw = [x['gross_bp'] for x in paths]
    ideal = [x['ideal_gross_bp'] for x in paths]
    target = [10000*abs(x['entry']-x['target'])/x['entry'] for x in filled]
    risk = [10000*abs(x['entry']-x[name]['stop_px'])/x['entry'] for x in filled]
    hold = [x[name]['exit_s']-x['fill_s'] for x in filled]
    return dict(candidates=len(trace),
                eligible=len(rows),pending=dict(Counter(x['state'] for x in rows)),
                n=len(filled),fill_days=len(dates),reasons=dict(Counter(x['reason'] for x in paths)),
                realized=rates(raw),ideal_stop=rates(ideal),
                fill_second_stop=sum(x['fill_s']==x[name]['exit_s'] and x[name]['reason']=='stop' for x in filled),
                ambiguous_fill=sum(x['ambiguous_fill'] for x in filled),
                stop_target_same_second=sum(x['simultaneous_stop_target'] for x in paths),
                fill_second_target_ignored=sum(x['ignored_fill_second_target'] for x in paths),
                median_hold_s=r(np.median(hold)) if hold else None,
                median_stop_bp=r(np.median(risk)) if risk else None,
                median_target_bp=r(np.median(target)) if target else None,
                target_le_10bp=sum(v<=10 for v in target))

def paired_delta(trace):
    matched = [x for x in trace if x['state']=='filled']
    diff = [x['structural']['gross_bp']-x['two_ticks']['gross_bp'] for x in matched]
    return dict(n=len(diff),structural_minus_two_bp=r(np.mean(diff)) if diff else None,
                better=sum(d>0 for d in diff),same=sum(d==0 for d in diff),
                worse=sum(d<0 for d in diff))

def subs(trace):
    yield 'all',trace
    for key,vals in {'window':['first23','last7'],'session':['regular','outside'],
                     'side':['long','short'],'alignment':['aligned','counter','neutral','unknown']}.items():
        for val in vals:
            yield val,[x for x in trace if x[key]==val]
    for anchor in ('first23','last7'):
        for kind in ('regular','outside','aligned','counter'):
            yield anchor+'/'+kind,[x for x in trace if x['window']==anchor and kind in (x['session'],x['alignment'])]

def summarize(tr):
    groups = {}
    for key,rows in subs(tr):
        groups[key] = {mode:{name:stats(rows,name,mode) for name in STOP_NAMES}
                      for mode in ('account','paired')}
        groups[key]['paired_delta']=paired_delta(rows)
    audit = {name:dict(Counter(x['account'][name] for x in tr)) for name in STOP_NAMES}
    return dict(admission=audit,groups=groups)

def validate_ledger(tr):
    for name in STOP_NAMES:
        free=0
        for x in tr:
            g=x['signal_s']
            status=x['account'][name]
            if status=='busy':
                assert g<free
            elif status=='admitted':
                assert g>=free
                if x['state']=='filled':
                    t=x['fill_s']
                    y=x[name]
                    assert g+3<t<g+300
                    assert t<=y['exit_s']<=t+300 and y['exit_s']<=y['free_s']<=t+300
                    free=y['free_s']
                else:
                    free=x['free_s']
                    assert g<=free<=g+300

def run(source,directory):
    data,meta = load_seconds(source)
    p = dict(instrument='SOXL-USDT-SWAP',start_inclusive=START.isoformat(),
             end_exclusive=(START+timedelta(days=30)).isoformat(),
             last7_begins=(START+timedelta(days=23)).isoformat(),
             prints=sum(x['rows'] for x in meta),traded_seconds=sum(x['traded_seconds'] for x in meta),
             source_metadata=meta,
             notes=dict(groups='Assigned by signal time. Session and direction groups partition a single all-hours ledger. First23/last7 are descriptive slices.',
                        accounts='Each confirmation period, stop rule and fill model has a separate single-plan ledger, exclusive from decision through canceled/expired/closed. Conflict seconds skipped.',
                        paired='Same eligible fill per stop rule, with overlapping trades allowed. Use for per-setup stop comparisons only.',
                        clock='Times are integer seconds from start. Ignore last 600s of possible signals for complete followup. Reject signal close at/beyond quote or target. Early quote touches in seconds 0–3 cancel. Unfilled orders expire before second 300. Target touch cancels before entry. Same-second eligible quote fill and target cancel assumed filled, flag provided.',
                        exits='First stop hit at worst print of hit second, or target traded through by one tick after fill second. Stop first on ties. Expire at fill +300s at latest preceding print. Ideal-stop price is a sensitivity on the same path.',
                        units='Mean arithmetic bp of entry notional per filled trade. Fees 0/7/10bp are flat assumed round-trip costs. No funding, borrow, fill quantity, queue, order book, or liquidation model. Time exits at last print and passive fills at limit are approximations. No portfolio return inferred.',
                        sensitivity='touch assumes quote touch is fill rather than one tick through. Target still requires one tick through.'),
             scenarios={})
    found=0
    for period in ('15s','60s'):
        f=directory/f'candidates_{period}.csv'
        if not f.exists():
            continue
        found+=1
        rows=read_candidates(f)
        for fill,cross in (('through',1),('touch',0)):
            tr=simulate(data,rows,cross)
            validate_ledger(tr)
            out=summarize(tr)
            out['candidate_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
            p['scenarios'][f'{period}/{fill}']=out
            with gzip.open(directory/f'execution_{period}_{fill}.jsonl.gz','wt',encoding='utf-8') as h:
                for x in tr:
                    h.write(json.dumps(x,separators=(',',':'))+'\n')
            for k in STOP_NAMES:
                item=out['groups']['all']['account'][k]
                print(period,fill,k,item['n'],item['realized'])
    if not found:
        raise FileNotFoundError('No candidate CSVs')
    (directory/'execution_results.json').write_text(json.dumps(p,indent=2),encoding='utf-8')
    flat=[]
    for scenario,v in p['scenarios'].items():
        for group,d in v['groups'].items():
            for mode in ('account','paired'):
                for name,s in d[mode].items():
                    row=dict(scenario=scenario,group=group,mode=mode,stop=name)
                    row.update({k:v for k,v in s.items() if not isinstance(v,dict)})
                    for key in ('stop','target','time'):
                        row['exits_'+key]=s['reasons'].get(key,0)
                    for key in ('realized','ideal_stop'):
                        for cost,obj in s[key].items():
                            row[key+'_'+cost+'_mean_bp']=obj['mean_bp']
                            row[key+'_'+cost+'_wins']=obj['wins']
                    flat.append(row)
    with (directory/'execution_summary.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.DictWriter(h,list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    return p

if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).parent)
