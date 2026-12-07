"""30-day offline eight-coin replay. Use --symbol to run the decision pass in segments."""
from pathlib import Path
import argparse
import bisect
from collections import Counter
import csv
from functools import lru_cache
import gzip
import hashlib
import json
import logging
import math
import os
import sys

HERE = Path(__file__).resolve().parent
M = 60_000
H = 60*M
D = 24*H
S = 5*M
END = 1796570100000
DURATION = {'5m': S, '15m': 15*M, '1h': H, '4h':4*H, '1d':D}
RULE_BLOB = '218486c69227a9eccc2af0e148cd4ee7f06128ed'
VARIANTS = {k:.01 for k in ('baseline','4h_only','daily_only','either','no_macro','15m_direction')}
p = argparse.ArgumentParser()
p.add_argument('--repo', required=True, type=Path, help='V6.1.2-patch checkout at 80ba614')
p.add_argument('--out', type=Path, default=HERE/'results')
p.add_argument('--data', type=Path, default=HERE.parent/'data')
p.add_argument('--days', choices=[30,7], type=int, default=30)
group=p.add_mutually_exclusive_group()
group.add_argument('--symbol', help='decision pass for one symbol')
group.add_argument('--combine', action='store_true', help='use all finished symbol passes to replay account')
a=p.parse_args()
START=END-a.days*D
repo=a.repo.resolve()
out=a.out.resolve()
parts=out/'parts'
parts.mkdir(parents=True,exist_ok=True)
b=(repo/'brooks_rules.py').read_bytes().replace(b'\r\n',b'\n')
assert hashlib.sha1(f'blob {len(b)}'.encode()+bytes([0])+b).hexdigest()==RULE_BLOB
script_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
sys.path[:0]=[str(repo),str(repo/'PA_Agent'),str(HERE)]
for k in tuple(os.environ):
    if k.startswith(('PA_','OKX_')): del os.environ[k]
os.environ.update(PA_ENTRY_PROFILE='macro_trend_3r',PA_FIRST_ENTRY_STRENGTH_MODE='structural',PA_EQUATION_INCLUDE_COSTS='1')
def offline(e,args):
    if e.startswith('socket.') or e in ('subprocess.Popen','os.system','os.exec','os.posix_spawn'):
        raise RuntimeError('offline: '+e)
sys.addaudithook(offline)
logging.disable(logging.CRITICAL)
import pa_rules_run
import brooks_rules as br
import inspect
# Diagnostic only: retain every downstream rule and temporarily record rather
# than reject the macro flags; reconstruct exact trade subsets for each arm.
# No production file or default changes; this module is offline only.
source=inspect.getsource(br.decide)
needle='if not (ok_4h and ok_1d):'
assert source.count(needle)==1
source=source.replace(needle,"global _replay_flags\n        _replay_flags=(ok_4h,ok_1d)\n        if False:")
br._replay_flags=None
exec(compile(source,'<offline-macro-gate-ablation>','exec'),br.__dict__)
from pa_agent.data.base import KlineBar,normalize_kline_bar
from pa_agent.data.snapshot import build_analysis_frame
import base_engine as sim
from research.range_mtf_pool import POOL

tick={k.split('-')[0]:float(v['tick_size']) for k,v in POOL.items() if v['asset_type']=='crypto'}
assert set(tick)==set(sim.UNITS)
assert br.MACRO_MIN_STOP_PCT==VARIANTS['baseline']
if a.symbol and a.symbol not in tick:p.error(f'unknown {a.symbol}')

def save(p,v):
    s=json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    if p.suffix=='.gz': p.write_bytes(gzip.compress(s.encode(),mtime=0))
    else: p.write_text(s,encoding='utf8')

def csvout(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as fh:
        cols=dict.fromkeys(k for r in rows for k in r)
        w=csv.DictWriter(fh,fieldnames=list(cols))
        w.writeheader()
        w.writerows(rows)

def load_market(sym):
    raw=(a.data/f'{sym}.json.gz').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    data=json.loads(gzip.decompress(raw))
    result={}
    for period,candles in data.items():
        tf=period.lower()
        if tf not in ('5m','4h','1d'):continue
        step=DURATION[tf]
        times=[r[0] for r in candles]
        assert times==list(range(times[0],times[-1]+step,step)),(sym,tf,'gap/order')
        assert (times[0]+(8*H if tf=='1d' else 0))%step==0,(sym,tf,'alignment')
        assert times[-1]+step <= END < times[-1]+2*step,(sym,tf,'tail')
        assert all(len(r)==6 and all(math.isfinite(v) for v in r)
                   and r[2]>=max(r[1],r[4]) and 0<r[3]<=min(r[1],r[4]) and r[5]>=0
                   for r in candles),(sym,tf,'ohlcv')
        result[tf]={r[0]:r for r in candles}
    five=result['5m']
    for tf in ('15m','1h'):
        step=DURATION[tf]
        entries={}
        for t in range((min(five)+step-1)//step*step,END-step+1,step):
            chunk=[five[u] for u in range(t,t+step,S)]
            entries[t]=[t,chunk[0][1],max(r[2] for r in chunk),min(r[3] for r in chunk),chunk[-1][4],sum(r[5] for r in chunk)]
        result[tf]=entries
    for tf in ('15m','1h','4h','1d'):
        minimum=40 if tf=='1d' else 150
        assert sum(t+DURATION[tf]<=START for t in result[tf])>=minimum,(sym,tf,'warmup')
    return result,digest

def newbar(z):
    t,o,h,l,c,v=z
    return normalize_kline_bar(KlineBar(seq=0,ts_open=t,open=o,high=h,low=l,close=c,volume=v,closed=True))

def scan(sym):
    raw,digest=load_market(sym)
    rows={tf:[newbar(r) for r in arr.values()] for tf,arr in raw.items() if tf!='5m'}
    ends={tf:[r.ts_open+DURATION[tf] for r in arr] for tf,arr in rows.items()}
    @lru_cache(maxsize=12)
    def frame(tf,i):
        assert i>=150 and ends[tf][i-1]<=now
        return build_analysis_frame(rows[tf][i-150:i][::-1],100,sym,tf,now_ms=ends[tf][i-1])
    @lru_cache(maxsize=12)
    def ma(tf,i):
        assert i>=40 and ends[tf][i-1]<=now
        return br.ma_state([r.close for r in rows[tf][i-40:i][::-1]])
    @lru_cache(maxsize=6)
    def decide(main,early,i,j,k,d,u):
        f=frame(main,i)
        fe=frame(early,j)
        ma4=ma('4h',k)
        mad=ma('1d',d)
        br._replay_flags=None
        x=br.decide(f,tick[sym],early_frame=fe,stance='均衡',trend_ma=None,htf_4h_ma=ma4,htf_1d_ma=mad)
        assert x['outcome']!='error'
        flags=br._replay_flags
        m15=ma('15m',u)
        # absences occur before the higher timeframe test and must remain unchanged.
        if flags is None:
            assert x['outcome']!='trade'
            return {v:x for v in VARIANTS}
        a,b=flags
        side=(x.get('plan') or {}).get('order_direction')
        direction15=bool(m15 and (m15['above'] if side=='做多' else m15['below'])) if side else False
        gates={'baseline':a and b,'4h_only':a,'daily_only':b,'either':a or b,'no_macro':True,'15m_direction':direction15 if side else True}
        wait={'outcome':'wait','reason':'macro/15m conditions not met'}
        return {v:x if pass_ else wait for v,pass_ in gates.items()}
    scans=[]
    offers={v:[] for v in VARIANTS}
    counts={v:Counter() for v in VARIANTS}
    for now in range(START,END,15*M):
        indices={tf:bisect.bisect_right(xs,now) for tf,xs in ends.items()}
        for main,early in [('4h','1h'),('1h','15m')]:
            rs=decide(main,early,indices[main],indices[early],indices['4h'],indices['1d'],indices['15m'])
            base=rs['baseline']
            scans.append(dict(symbol=sym,t=now,tf=main,outcome=base['outcome'],reason=base['reason']))
            for v,x in rs.items():
                counts[v][x['outcome']]+=1
                if x['outcome']=='trade':
                    offers[v].append(dict(sym=sym,tf=main,t=now,plan=x['plan']))
    assert len(scans)==a.days*192
    save(parts/f'{sym}.json.gz',dict(sym=sym,start=START,end=END,script_sha=script_sha,data_sha256=digest,offers=offers,scans=scans,counts=counts))
    print(sym, len(scans),len(offers['baseline']),flush=True)

def combine():
    offers={v:[] for v in VARIANTS}
    counts={v:Counter() for v in VARIANTS}
    market={}
    scans=[]
    manifest=json.loads((a.data/'sha256.json').read_text('utf8'))
    for sym in tick:
        raw,digest=load_market(sym)
        assert manifest[sym]==digest
        part=json.loads(gzip.decompress((parts/f'{sym}.json.gz').read_bytes()))
        assert (part['start'],part['end'],part['sym'],part['script_sha'],part['data_sha256'])==(START,END,sym,script_sha,digest)
        market[sym]={t:r[1:5] for t,r in raw['5m'].items()}
        for v in VARIANTS:
            offers[v].extend(part['offers'][v])
            counts[v].update(part['counts'][v])
        scans.extend(part['scans'])
    save(out/'events.json',offers)
    save(out/'counts.json',counts)
    stream=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in scans)
    (out/'scans.jsonl.gz').write_bytes(gzip.compress(stream.encode(),mtime=0))
    periods=[('last7d',END-7*D,END)]
    if a.days==30:periods[:0]=[('30d',START,END),('pre23d',START,END-7*D)]
    results=[]
    for loc,st,en in periods:
        for v in VARIANTS:
            at=sim.groups(offers[v],st,en)
            for delay in (0,5):
                for fee in (10,15):
                    paths=[sim.run(at,market,st,en,S,fee,order=o,delay=delay) for o in ('ohlc','olhc')]
                    equal=paths[0]['records']==paths[1]['records']
                    for item in paths:
                        results.append(dict(period=loc,variant=v,order_equal=equal,records=item['records'],daily=item['daily'],**item['summary']))
    save(out/'summary.json',results)
    csvout('summary.csv',[{k:v for k,v in item.items() if k not in ('counts','records','daily')} for item in results])
    fields=('period','variant','fee_bp','delay','order')
    csvout('records.csv',[{**{k:item[k] for k in fields},**r} for item in results for r in item['records']])
    for r in results:
        if r['fee_bp']==10 and r['order']=='ohlc':
            print(r['period'],r['variant'],r['delay'],r['plans'],r['closed'],r['wins'],round(r['closed_net'],2),r['order_equal'])

if not a.combine:
    for s in ([a.symbol] if a.symbol else tick):
        scan(s)
if not a.symbol: combine()
