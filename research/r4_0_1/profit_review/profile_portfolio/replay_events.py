"""Fresh 5m range-only decisions -> resting orders -> partial exits -> shared 10x paper account."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
import gzip
import hashlib
import json
import math
import sys

HERE = Path(__file__).resolve().parent
P = HERE.parent
sys.path[:0] = [str(P/"staged"),str(P/"portfolio")]
import portfolio_replay as prior
from profile_inputs import args,candles,cycle,MS,TICKS,STOCK,stock_flat
from stage_steps import stage_steps

START, MID, OLD_END, FINISH = prior.START,prior.MID,prior.END,1796175600000
SYMS = prior.STOCKS + prior.CRYPTO


def key(sym,p):
    return (sym,p["side"],p["tier"])


@lru_cache(None)
def bars(sym):
    return {b[0]+MS:b for b in candles("range",sym)[1] if START<=b[0]+MS<=FINISH}


def one_target(q, t, bar):
    _,op,high,low,last = bar
    p,s=q["plan"],q["sign"]
    sl,tp,e = p["stop"],p["tp1"],p["entry"]
    adverse,favorable=(low,high) if s==1 else (high,low)
    if s*(adverse-sl)<=0:
        price=min(op,sl) if s==1 else max(op,sl)
        typ="SL"
    elif s*(favorable-tp)>=0 and (t!=q["fill"] or s*(op-e)<=0 or s*(last-tp)>=0):
        price,typ=tp,"TP1"
    elif q["sym"] in STOCK and stock_flat("range","range",t):
        price,typ=last,"session"
    else:
        return [],q["remaining_lots"],sl,0,False,0
    return [(typ,q["remaining_lots"],price,t,None)],0,None,int(typ=="TP1"),False,0


class Simulation:
    def __init__(self,bps,model,lot_floor,reissue=True):
        self.bps, self.model, self.floor, self.reissue = bps,model,lot_floor,reissue
        self.working, self.held, self.used = {},{},{}
        self.daily, self.last_loss = defaultdict(float),{}
        self.orders,self.legs,self.closed=[],[],[]
        self.count=Counter()
        self.equity=self.peak=500.
        self.dd=self.dd_pct=self.margin_peak=self.risk_peak=0.
        self.last_box={}

    def amounts(self):
        margin=sum(q["margin"] for q in (*self.working.values(),*self.held.values()))
        risk=sum(q["risk"] for q in (*self.working.values(),*self.held.values()))
        return margin,risk

    def budget(self):
        quota=round(max(250,min(1000,self.equity)),2)
        limit=round(min(quota,500)*.18+max(0,quota-500)*.10,2)
        return quota,limit

    def cancel(self,k,t,why):
        q=self.working.pop(k)
        q["status"],q["end"]=why,t
        self.count[why]+=1

    def preempt(self,sym,plans,t):
        """r4 pre-emption compares planned base margins with still-unfilled reservations."""
        requested=0.
        for k,p in plans.items():
            if k in self.working or any(h[:2]==k[:2] for h in self.held):
                continue
            base=cycle.POOL_BY_SYMBOL[sym]["long_margin" if p["side"]=="long" else "short_margin"]
            requested+=base*cycle.RANGE_MARGIN_FACTOR*(cycle.RANGE_EDGE_TIER_WEIGHT if p["tier"]=="edge" else 1)
        shortfall=requested-(self.budget()[0]-sum(q["margin"] for q in self.working.values()))
        if requested<=0 or shortfall<=0 or not cycle.QUOTA_PREEMPT_ENABLED:
            return
        self.count["preempt_shortfall"]+=1
        score=max(p["expectancy_r"] for p in plans.values())
        candidates=[(q["placed"],q["plan"]["expectancy_r"],k) for k,q in self.working.items()
                    if k[0]!=sym and not any(h[:2]==k[:2] for h in self.held)
                    and t-q["placed"]>=cycle.QUOTA_PREEMPT_MIN_AGE_MIN*60000
                    and q["plan"]["expectancy_r"]<=score+cycle.QUOTA_PREEMPT_MIN_EXP_GAP]
        for _,_,k in sorted(candidates):
            shortfall-=self.working[k]["margin"]
            self.cancel(k,t,"preempt_cancel")
            if shortfall<=0:
                break

    def request(self,sym,p,box,t):
        k=key(sym,p)
        held=any(z[:2]==k[:2] for z in self.held)
        if held:
            self.count["blocked_same_side"]+=1
            return
        live={k[0] for k in (*self.working,*self.held) if (k[0] in STOCK)==(sym in STOCK)}
        group=prior.GROUPS.get(sym)
        if sym not in live and (len(live)>=3 or (group and sum(prior.GROUPS.get(y)==group for y in live)>=(2 if group=="majors" else 1))):
            self.count["market_or_correlation_block"]+=1
            return
        if t-self.last_loss.get(sym,0)<=2*3600000:
            self.count["cooldown_block"]+=1
            return
        quota,limit=self.budget()
        margin,risk=self.amounts()
        weight=.25 if p["tier"]=="edge" else .5
        available=min(quota*.04*weight,limit-max(0,-self.daily[self.day])-risk)
        if available<=0:
            self.count["risk_block"]+=1
            return
        e=p["entry"]
        loss=abs(e-p["stop"])+e*p["cl"]
        wanted=available/(10*loss/e)
        free=min(200,quota-margin,self.equity-margin)
        if free+1e-9<min(5,wanted):
            self.count["margin_block"]+=1
            return
        units=min(wanted,free)*10/e
        meta=TICKS[sym+"-USDT-SWAP"]
        step=float(meta["ct_val"])*float(meta["lot_sz"])
        if self.floor:
            lots=math.floor(units/step+1e-12)
            if lots*float(meta["lot_sz"])+1e-12<float(meta.get("min_sz",meta["lot_sz"])):
                self.count["lot_block"]+=1
                return
            units=lots*step
        else:
            lots=360000000
        q=dict(sym=sym,plan=p.copy(),box=box,side=p["side"],tier=p["tier"],placed=t,fill=0,end=0,
               sign=1 if p["side"]=="long" else -1,units=units,lots=lots,remaining_lots=lots,margin=units*e/10,
               risk=units*loss,initial_margin=units*e/10,initial_risk=units*loss,
               status="pending",gross=0.,net=0.,tp=0,be=False)
        self.working[k]=q
        self.used[k]=e
        self.orders.append(q)
        self.count["placed"]+=1
        now_margin,now_risk=self.amounts()
        self.margin_peak=max(self.margin_peak,now_margin)
        self.risk_peak=max(self.risk_peak,now_risk)

    def settled(self,q,exits,t):
        p=q["plan"]
        for typ,lots,px,at,_ in exits:
            assert at==t
            units=q["units"]*lots/q["lots"]
            gross=units*q["sign"]*(px-p["entry"])
            fee=units*p["entry"]*(p["cw"] if typ.startswith("TP") else p["cl"])
            delta=gross-fee
            q["net"]+=delta
            q["gross"]+=gross
            self.daily[self.day]+=delta
            self.equity+=delta
            self.legs.append(dict(sym=q["sym"],side=q["side"],tier=q["tier"],box=q["box"],placed=q["placed"],
                                  fill=q["fill"],time=t,kind=typ,units=units,price=px,gross=gross,cost=fee,net=delta))

    def finish(self,k,q,t,why):
        q["status"],q["end"]=why,t
        q["remaining_lots"]=0
        q["margin"]=q["risk"]=0.
        self.closed.append(q)
        if q["net"]<0:
            self.last_loss[q["sym"]]=t
        del self.held[k]

    def observe(self,t):
        self.day=datetime.fromtimestamp(t/1000,prior.BJ).date()
        for k,q in list(self.working.items()):
            _,op,hi,lo,last=bars(q["sym"])[t]
            p=q["plan"]
            if not (lo<=p["entry"] if q["sign"]==1 else hi>=p["entry"]):
                continue
            q["fill"],q["status"]=t,"open"
            if any(h[:2]==k[:2] for h in self.held):
                self.count["same_side_addons_requiring_merged_guard"]+=1
            self.held[k]=self.working.pop(k)
            self.count["filled"]+=1
            if self.model!="full_tp1":
                args=dict(sign=q["sign"],e=p["entry"],sl=p["stop"],tp=[p[x] for x in ("tp1","tp2","tp3") if p[x]],
                          stages=p["stages"],group="range",sym=q["sym"],kind="limit",fill=t,horizon=FINISH,
                          system="range",cw=p["cw"],cl=p["cl"],tick=float(TICKS[q["sym"]+"-USDT-SWAP"]["tick_sz"]))
                q["path"]=stage_steps(args,self.model,lots=q["lots"],activate_at_fill=False)
        for k,q in list(self.held.items()):
            if self.model=="full_tp1":
                legs,rem,sl,tp,moved,ambig=one_target(q,t,bars(q["sym"])[t])
            else:
                at,legs,rem,sl,tp,moved,ambig=next(q["path"])
                assert at==t
            self.settled(q,legs,t)
            q.update(remaining_lots=rem,tp=tp,be=moved,ambiguous_bars=ambig)
            if not rem:
                self.finish(k,q,t,legs[-1][0])
                continue
            e=q["plan"]["entry"]
            units=q["units"]*rem/q["lots"]
            q["margin"]=units*e/10
            q["risk"]=units*(max(0,q["sign"]*(e-sl))+e*q["plan"]["cl"])
        for sym in {k[0] for k in self.held}:
            active=[(k,q) for k,q in self.held.items() if k[0]==sym]
            if len({k[1] for k,_ in active})>1:
                old=min(active,key=lambda x:(x[1]["fill"], x[0][1]!="long"))[0][1]
                for k,q in active:
                    if k[1]==old:
                        self.settled(q,[("reverse",q["remaining_lots"],bars(sym)[t][4],t,None)],t)
                        self.finish(k,q,t,"reverse")
        for k in list(self.working):
            if any(h[:2]==k[:2] and (v["tp"] or v["be"]) for h,v in self.held.items()):
                self.cancel(k,t,"tp_guard_cancel")
        self.peak=max(self.peak,self.equity)
        self.dd=max(self.dd,self.peak-self.equity)
        self.dd_pct=max(self.dd_pct,100*(1-self.equity/self.peak))

    def decide(self,t,signals):
        active={k[0] for k in (*self.held,*self.working)}
        _,limit=self.budget()
        tripped=self.daily[self.day]<=-limit
        if tripped:
            self.count["breaker_ticks"]+=1
        def priority(sym):
            score=max((p["expectancy_r"] for p in signals.get(sym,{}).get("plans",[])),default=-9)
            return (sym not in active,-score,SYMS.index(sym))
        for sym in sorted(set(signals)|active|{k[0] for k in self.used},key=priority):
            s=signals.get(sym,{})
            box=s.get("box")
            plans={key(sym,p):p for p in s.get("plans",[])}
            cooldown=t-self.last_loss.get(sym,0)<=2*3600000
            height=s.get("height",0)
            for k,q in list(self.working.items()):
                if k[0]!=sym:
                    continue
                same_side=any(h[:2]==k[:2] for h in self.held)
                reason=("breaker_cancel" if tripped else "cooldown_cancel" if cooldown else
                        "cancel" if not plans else "box_changed" if q["box"]!=box else
                        "cancel" if k not in plans else
                        "reprice" if not same_side and k in plans and abs(q["plan"]["entry"]-plans[k]["entry"])>.1*height+1e-12 else None)
                if reason:
                    self.cancel(k,t,reason)
            for k,e in list(self.used.items()):
                if k[0]==sym and (k not in plans or self.last_box.get(sym)!=box or abs(plans[k]["entry"]-e)>.1*height+1e-12):
                    del self.used[k]
            self.last_box[sym]=box
            if tripped:
                continue
            if plans and not cooldown:
                self.preempt(sym,plans,t)
            for k,p in sorted(plans.items(), key=lambda item:(item[0][1]!="long",item[0][2]=="edge")):
                if k not in self.working and (self.reissue or k not in self.used):
                    self.request(sym,p,box,t)

    def summary(self):
        closed=self.closed
        def part(group):
            return {"count":len(group),"wins":sum(q["net"]>0 for q in group),"gross":math.fsum(q["gross"] for q in group),
                    "net":math.fsum(q["net"] for q in group)}
        boxes=defaultdict(float)
        for q in closed:
            boxes[f'{q["sym"]}/{q["box"]}']+=q["net"]
        assert abs(sum(q["net"] for q in (*closed,*self.held.values()))-(self.equity-500))<1e-7
        assert abs(sum(v["net"] for v in self.legs)-(self.equity-500))<1e-7
        return dict(total=part(closed),realized_including_open=self.equity-500,drawdown=self.dd,drawdown_pct=self.dd_pct,
                    first=part([q for q in closed if q["end"]<MID]),second=part([q for q in closed if MID<=q["end"]<=OLD_END]),
                    extension_new=part([q for q in closed if q["placed"]>OLD_END]),
                    extension_carried=part([q for q in closed if q["placed"]<=OLD_END<q["end"]]),
                    open_at_end=len(self.held),working_at_end=len(self.working),boxes=dict(boxes),
                    without_best_box=math.fsum(boxes.values())-max(boxes.values(),default=0),
                    margin_peak=self.margin_peak,risk_peak=self.risk_peak,counters=dict(self.count))


def main():
    desired=defaultdict(lambda:defaultdict(dict))
    with gzip.open(args.signals,"rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            desired[r["bps"]][r["t"]][r["symbol"]]=r
    runners=defaultdict(list)
    for line in args.runner_events.read_text(encoding="utf8").splitlines():
        r=json.loads(line)
        runners[(r["bps"],r["t"])].append(r)
    for sym in SYMS:
        assert len(bars(sym))==(FINISH-START)//MS+1
    result,orders,legs={},{},{}
    for b in (0,2,5):
        for model in ("full_tp1","staged_next_cycle","guard_5m_close"):
            settings=((False,True),(True,True),(True,False)) if model=="full_tp1" else ((False,True),(True,True))
            for floor,reissue in settings:
                sim=Simulation(b,model,floor,reissue)
                for t in range(START,FINISH+1,MS):
                    sim.observe(t)
                    for row in runners[(b,t)]:
                        if any(q["sym"]==row["symbol"] and q["side"]==row["side"] and
                               q["box"]==row["box"] for q in sim.held.values()):
                            raise ValueError("This replay needs a runner adjustment for this open holding: "+str(row))
                    sim.decide(t,desired[b][t])
                label=f"{b}_{model}_{'lot_floor' if floor else 'divisible'}"+("" if reissue else "_one_quote_control")
                result[label]=sim.summary()
                result[label]["potential_runner_events"]=sum(len(v) for (cost,_),v in runners.items() if cost==b)
                result[label]["runner_events_matching_an_open_holding"]=0
                orders[label]=[{k:v for k,v in q.items() if k!="path"} for q in sim.orders]
                legs[label]=sim.legs
    args.output.mkdir(parents=True,exist_ok=True)
    for file,content in (("summary.json",result),("order_events.json",orders),("exit_legs.json",legs)):
        (args.output/file).write_text(json.dumps(content,indent=2,allow_nan=False),encoding="utf-8")
    files=[args.signals,args.runner_events,args.meta,HERE/"replay_events.py",HERE/"stage_steps.py",
           HERE/"profile_inputs.py",Path(prior.__file__),args.repo/"auto_trade_cycle.py",args.repo/"trade_guard.py",
           args.repo/"brooks_rules.py",args.repo/"pa_agent_bridge_live_soxl.py"]
    files.extend(args.data/(s+"-USDT-SWAP_5m.jsonl.gz") for s in SYMS)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (args.output/"sources.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    for k,r in result.items():
        print(k,r["total"],r["drawdown"],r["counters"])


if __name__=="__main__":
    main()
