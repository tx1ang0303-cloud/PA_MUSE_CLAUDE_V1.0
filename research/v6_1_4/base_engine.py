"""Offline eight-coin, single-account first-touch simulation. See README for assumptions."""
import argparse,csv,gzip,json,math,sys
from pathlib import Path
from collections import defaultdict,Counter
from datetime import datetime,timezone
from functools import lru_cache
M=60000;H=M*60;DAY=24*H
UNITS={"ETH":.001,"LINK":.1,"BTC":.0001,"SOL":.01,"XRP":1.,"AVAX":.1,"DOGE":10.,"BNB":.01}
MAJORS={'BTC','ETH','SOL'}
def ts(v):return int(v) if isinstance(v,(float,int)) else round(datetime.fromisoformat(v.replace('Z','+00:00')).timestamp()*1000)
def iso(v):return datetime.fromtimestamp(v/1000,timezone.utc).isoformat()
def day(v):return (v+8*H)//DAY
def readjson(f):
    with (gzip.open(f,'rt',encoding='utf8') if f.name.endswith('.gz') else f.open(encoding='utf8')) as io:
        return list(map(json.loads,io)) if '.jsonl' in f.name else json.load(io)
def signals(root):
    if all((root/y).is_dir() for y in ('2024','2025','2026')):
        return [r for y in ('2024','2025','2026') for r in signals(root/y)]
    if (root/'offers.json').exists():return readjson(root/'offers.json')
    files=sorted(root.glob('signals-*.jsonl.gz'))
    if not files: files=sorted(root.glob('rr-*.json*'))
    assert len(files)==8,[f.name for f in files]
    events=[]
    for f in files:
        blob=readjson(f)
        events.extend(blob if isinstance(blob,list) else blob['plans'])
    return [q for q in events if all(q.get('flags',[True,True]))]
def loadmarket(d,start,end,step):
    rows={}
    for sym in UNITS:
        names=(f'{sym}-USDT-SWAP_15m.jsonl.gz',f'BINANCE_USDM_{sym}USDT_15m.jsonl.gz',f'{sym}.jsonl.gz')
        file=next(d/name for name in names if (d/name).is_file())
        bars={}
        with gzip.open(file,'rt',encoding='utf8') as io:
            for a in map(json.loads,io):
                if start-3*DAY <= a[0] < end:bars[int(a[0])]=tuple(map(float,a[1:5]))
        rows[sym]=bars
    return rows
def groups(offers,start,end):
    grouped=defaultdict(list)
    for q in offers:
        t=ts(q['t'])
        if not(start<=t<end):continue
        p=q['plan']
        key=(q['sym'],q['tf'],p['tier'],1 if p['order_direction']=='做多' else -1,p['entry_price'],p['stop_loss_price'],p['take_profit_price'])
        assert not p.get('pullback')
        grouped[key].append(t)
    at=defaultdict(list)
    for key,items in grouped.items():
        sym,tf,tier,sign,e,sl,tp=key
        assert tier in ('确认','提前') and sign*(e-sl)>0 and abs((tp-e)/(e-sl)-3)<1e-5
        life=({'4h':480,'1h':120} if tier=='确认' else {'4h':60,'1h':30})[tf]*M
        times=sorted(items);i=0
        while i<len(times):
            first=times[i];last=first
            while i+1<len(times) and times[i+1]==last+15*M:
                i+=1;last=times[i]
            i+=1
            deadline=min(first+life,last+15*M)
            at[first].append(dict(sym=sym,tf=tf,tier=tier,sign=sign,entry=e,sl=sl,tp=tp,plan_ts=first,deadline=deadline))
    for v in at.values():
        v.sort(key=lambda r:(r['tf']!='4h',list(UNITS).index(r['sym'])))
    return at
def metrics(b,t,step):
    h=t//H*H
    cur=b[t][0]
    ma50=(sum(b[h-i*H-step][3] for i in range(49))+cur)/50
    # 13 prior complete bars + current opening tick, as when fetch includes developing bar.
    tr=abs(cur-b[t-step][3])
    for j in range(1,14):
        u=t-j*15*M; a=[b[x] for x in range(u,u+15*M,step)]
        pc=b[u-step][3];tr+=max(pc,max(v[1] for v in a))-min(pc,min(v[2] for v in a))
    return cur/ma50-1,tr/14/cur
def leverage(sign,dist,trend,atr):
    lev=(25 if dist<=.01 else 15 if dist<=.02 else 10) if sign==1 else (15 if dist<=.01 else 10 if dist<=.02 else 5)
    tf=(1.2 if abs(trend)>.01 else 1 if abs(trend)>.005 else .9) if sign*trend>0 else .8
    vf=.8 if dist<atr else 1 if dist<2*atr else 1.2
    return max(1,min(20,max(3 if sign==1 else 2,int(lev*tf*vf*.7)),int(1/(3*dist+.01))))
def run(at,market,start,end,step,cost_bp,budget=True,order='ohlc',route=None,delay=0):
    fee=cost_bp/10000
    pending={};live={};acc=500.;daypnl=defaultdict(float);losses=defaultdict(list)
    records=[];curve=[];peak=500.;mdd=0.;last=500.;seenmax=0;pendingmax=0;daymax=0.
    max_realized=500.;mdd_realized=0.;max_total=0.
    last_day=day(start);previous=start
    def mark(t):
        return acc+sum(r['qty']*(r['sign']*(market[s][t][3]-r['fill'])-fee*r['fill']) for s,r in live.items())
    def openrisk():
        res=sum(r['risk'] for r in pending.values())
        for r in live.values():
            res+=r['qty']*(abs(r['sl']-r['fill'])+.0012*r['fill'])
        return res
    def cap():return max(250,min(1000,round(acc,2)))
    for t in range(start,end,step):
        if day(t)!=last_day:
            curve.append(dict(t=iso(t),cash=acc,equity=last))
            last_day=day(t)
        if not (live or pending or t in at):continue
        for s in list(pending):
            if t>=pending[s]['deadline']:
                pending.pop(s)['status']='withdrawn_or_expired'
        for q in at.get(t,[]):
            if route and q['tf']!=route:continue
            r=dict(q);records.append(r)
            s=r['sym'];sign=r['sign'];e=r['entry'];sl=r['sl']
            if s in live:r['status']='same_symbol';continue
            if s in pending and pending[s]['tf']=='4h' and r['tf']=='1h':r['status']='4h_priority';continue
            if s in pending:pending.pop(s)['status']='replaced'
            busy=set(live)|set(pending)
            if len(busy)>=5:r['status']='slots';continue
            if s in MAJORS and len(busy&MAJORS)>=2:r['status']='majors';continue
            if sum(v>=t-2*H for v in losses[s])>=2:r['status']='loss_cooldown';continue
            tr,atr=metrics(market[s],t,step)
            if atr<.0015:r['status']='atr';continue
            if sign*tr<-.005:r['status']='ma50';continue
            lost=max(0,-daypnl[day(t)])
            quota=cap()
            full=.01*quota
            room=.03*quota-lost-openrisk()
            if budget and room+1e-9<min(full,1.):r['status']='daily_budget';continue
            risktarget=min(room,full) if budget else full
            leverage_=leverage(sign,abs(e-sl)/e,tr,atr)
            desired=risktarget/(abs(e-sl)+.0012*e)
            used=sum(v['qty']*v.get('fill',v['entry'])/v['lever'] for v in [*live.values(),*pending.values()])
            avail=min(200,quota-used,.95*(acc-used))
            if avail<min(5,desired*e/leverage_):r['status']='margin';continue
            qty=math.floor(min(desired,avail*leverage_/e)/UNITS[s]+1e-9)*UNITS[s]
            if qty<=0:r['status']='minlot';continue
            r.update(qty=qty,lever=leverage_,risk=risktarget,scaled=risktarget<full-1e-6,pre_room=room,book=acc,status='pending')
            if budget:assert openrisk()+lost+risktarget<=.03*quota+1e-7
            pending[s]=r
            max_total=max(max_total,openrisk()/quota)
        pendingmax=max(pendingmax,len(pending)+len(live))
        for s in [*pending,*live]:
            r=pending.get(s) or live[s]
            sign=r['sign'];e=r['entry'];sl=r['sl'];tp=r['tp']
            o,h,l,c=market[s][t]
            for i,v in enumerate((o,h,l,c) if order=='ohlc' else (o,l,h,c)):
                if r['status']=='pending':
                    if sign*(v-sl)<=0:
                        pending.pop(s)['status']='invalidated';break
                    if sign*(v-e)<0:continue
                    if t<r['plan_ts']+delay*M:pending.pop(s)['status']='missed';break
                    r.update(fill=v if i==0 else e,fill_ts=t,status='open')
                    live[s]=pending.pop(s)
                    seenmax=max(seenmax,len(live))
                if sign*(v-sl)>0 and sign*(v-tp)<0:continue
                winning=sign*(v-tp)>=0;ex=tp if winning else (v if i==0 else sl)
                gross=sign*(ex-r['fill'])*r['qty']
                cost=fee*r['fill']*r['qty'];net=gross-cost
                r.update(status='tp' if winning else 'sl',exit_ts=t,exit=ex,gross=gross,cost=cost,net=net,net_r=net/(abs(e-sl)*r['qty']))
                acc+=net;daypnl[day(t)]+=net
                if net<0:losses[s].append(t+step)
                del live[s];break
        equity=mark(t);peak=max(peak,equity);mdd=max(mdd,(peak-equity)/peak)
        max_realized=max(max_realized,acc);mdd_realized=max(mdd_realized,(max_realized-acc)/max_realized)
        last=equity
    curve.append(dict(t=iso(end),cash=acc,equity=last))
    counts=dict(Counter(r['status'] for r in records))
    closed=[r for r in records if 'net' in r]
    assert abs(acc-500-sum(r['net'] for r in closed))<1e-8
    profit=sum(r['net'] for r in closed if r['net']>0);loss=-sum(r['net'] for r in closed if r['net']<0)
    first=[r for r in closed if r['fill_ts']<(start+end)/2];second=[r for r in closed if r['fill_ts']>=(start+end)/2]
    return dict(summary=dict(start=iso(start),end_exclusive=iso(end),budget=budget,fee_bp=cost_bp,route=route or 'both',order=order,delay=delay,plans=len(records),fills=len(closed)+len(live),closed=len(closed),wins=sum(r['net']>0 for r in closed),losses=sum(r['net']<0 for r in closed),open=len(live),loss_dollars=loss,profit_dollars=profit,pf=profit/loss if loss else None,closed_net=acc-500,closed_return_pct=(acc-500)/5,open_net=last-acc,terminal_return_pct=(last-500)/5,fee=sum(r['cost'] for r in closed),net_r=sum(r['net_r'] for r in closed),mdd_mtm_pct=mdd*100,mdd_realized_pct=mdd_realized*100,max_positions=seenmax,max_booked=pendingmax,max_risk_open_at_admission_pct=max_total*100,preflight_scaled=sum(r.get('scaled',False) for r in records),scaled_filled=sum(r.get('scaled',False) and 'fill' in r for r in records),first_half_n=len(first),first_half_net=sum(r['net'] for r in first),second_half_n=len(second),second_half_net=sum(r['net'] for r in second),counts=counts),records=records,daily=curve)
def cli():
    p=argparse.ArgumentParser()
    for k in ('signals','market','out','start','end'):p.add_argument('--'+k,required=True)
    p.add_argument('--bar',type=int,default=15)
    args=p.parse_args()
    src,raw,out=map(Path,(args.signals,args.market,args.out))
    start,end=ts(args.start),ts(args.end);step=args.bar*M
    assert not start%step and not end%step
    out.mkdir(exist_ok=True,parents=True)
    market=loadmarket(raw,start,end,step)
    offers=signals(src);at=groups(offers,start,end)
    print('total offers',len(offers),'grouped',sum(len(v) for v in at.values()),flush=True)
    allsum={}
    specs=[('main',10,True,None,0),('stress',15,True,None,0),('no_day_budget',10,False,None,0),('1h_only',10,True,'1h',0),('4h_only',10,True,'4h',0),('delay_one_bar',10,True,None,args.bar)]
    for name,cost,budget,route,delay in specs:
        one=run(at,market,start,end,step,cost,budget,'ohlc',route,delay)
        two=run(at,market,start,end,step,cost,budget,'olhc',route,delay)
        summary=one['summary']
        summary['alt_order_equal']=(one['records']==two['records'])
        summary['alt_terminal_return_pct']=two['summary']['terminal_return_pct']
        allsum[name]=summary
        with gzip.open(out/(name+'.json.gz'),'wt',encoding='utf8') as io:json.dump(one,io,ensure_ascii=False)
        if not summary['alt_order_equal']:
            with gzip.open(out/(name+'_olhc.json.gz'),'wt',encoding='utf8') as io:json.dump(two,io,ensure_ascii=False)
        print(name,summary['fills'],summary['closed'],summary['wins'],round(summary['closed_net'],2),round(summary['terminal_return_pct'],2),round(summary['mdd_mtm_pct'],2),summary['alt_order_equal'],flush=True)
    (out/'portfolio_summary.json').write_text(json.dumps(allsum,indent=2,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':cli()
