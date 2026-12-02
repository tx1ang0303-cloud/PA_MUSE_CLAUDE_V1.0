"""Offline five-minute comparison using an isolated copy of the production rules.
All input paths are passed explicitly or located next to this script. No exchange or account calls.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import multiprocessing
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
path_options = argparse.ArgumentParser(add_help=False)
path_options.add_argument("--repo", type=Path, default=HERE.parents[3])
path_options.add_argument("--data", type=Path, default=HERE.parents[1] / "profit_review" / "consolidated_history")
path_options.add_argument("--meta", type=Path, default=HERE.parents[1] / "profit_review" / "instrument_ticks.json")
path_options.add_argument("--tz-wheel-dir", type=Path, default=None)
_paths, _ = path_options.parse_known_args()
REPO, DATA, META = _paths.repo.resolve(), _paths.data.resolve(), _paths.meta.resolve()
TZ_WHEEL_DIR = _paths.tz_wheel_dir.resolve() if _paths.tz_wheel_dir else None
sys.path[:0] = [str(REPO), str(REPO / "PA_Agent")]
if TZ_WHEEL_DIR and TZ_WHEEL_DIR.exists():
    sys.path.extend(str(p) for p in TZ_WHEEL_DIR.glob("tzdata*.whl"))
os.environ["PA_EQUATION_INCLUDE_COSTS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import pa_headless_run
import brooks_rules as rules
import auto_trade_cycle as cycle
from pa_agent.data.base import KlineBar, normalize_kline_bar
from pa_agent.data.snapshot import build_analysis_frame

MS = 300_000
DAY = 86_400_000
CN = timezone(timedelta(hours=8))
CRYPTO = "ETH LINK BTC SOL XRP AVAX DOGE BNB".split()
STOCK = "SOXL TQQQ NVDA TSLA PLTR MSTR COIN QQQ".split()
def utc_ms(s):
    return int(datetime.fromisoformat(s).timestamp() * 1000)

# Same intersection for all contracts, regardless of split requested by the caller.
# At start every symbol has already had more than 1.5 calendar days of history.
START = utc_ms("2026-11-23T01:35:00+00:00")
END = utc_ms("2026-12-01T11:45:00+00:00")
HALF = (START + END) // 2

def clock(t):
    return datetime.fromtimestamp(t / 1000, CN).isoformat(timespec="minutes")

@dataclass
class Ticket:
    symbol: str
    variant: str
    side: str
    tier: str
    episode: int
    placed: int
    entry: float
    stop: float
    tp: float
    cw: float
    cl: float
    baseline_eligible: bool
    box_id: str
    fill: int = 0
    exit: int = 0
    result: str = "pending"
    net_r: float | None = None
    gross_r: float | None = None
    ambiguous: bool = False
    best_case_r: float | None = None
    first_fill: bool = False
    tie_first: bool = False
    later_fixed_first_at: int = 0
    alignment_status: str = ""

def signed_gain(ticket, px):
    return (1 if ticket.side == "long" else -1) * (px - ticket.entry)

def close(ticket, t, result, px):
    risk = abs(ticket.entry - ticket.stop)
    gross = signed_gain(ticket, px) / risk
    cost = (ticket.cw if result == "TP1" else ticket.cl) * ticket.entry / risk
    ticket.exit, ticket.result = t, result
    ticket.gross_r, ticket.net_r = gross, gross - cost

class Book:
    """Each side/tier retains its own resting price. Outcomes are equal-initial-risk tickets."""
    def __init__(self, symbol, variant):
        self.symbol, self.variant = symbol, variant
        self.all = []
        self.open = {}
        self.work = {}
        self.used = {}
        self.currently_eligible = False
        self.episode = 0
        self.first = set()
        self.stats = Counter()
        self.daily = defaultdict(Counter)
        self.id_seen = set()
        self.last_box = ""

    def observe(self, row, t, force_flat=False):
        _, op, hi, lo, last, _ = row
        new = set()
        first_by_episode = defaultdict(list)
        for k, q in list(self.work.items()):
            if (lo <= q.entry if q.side == "long" else hi >= q.entry):
                q.fill = t
                q.result = "open"
                self.open[k] = q
                del self.work[k]
                new.add(k)
                if q.episode not in self.first:
                    first_by_episode[q.episode].append(q)
        for ep, group in first_by_episode.items():
            self.first.add(ep)
            # If several tiers or directions touch in the same candle the order cannot be known.
            # Only record unique first fills in the first-fill subset.
            if len(group) == 1:
                group[0].first_fill = True
            else:
                for q in group:
                    q.tie_first = True
        for k, q in list(self.open.items()):
            long = q.side == "long"
            sl = lo <= q.stop if long else hi >= q.stop
            tp = hi >= q.tp if long else lo <= q.tp
            if tp and (sl or (k in new and not ((op <= q.entry or last >= q.tp) if long else (op >= q.entry or last <= q.tp)))):
                q.ambiguous = True
                q.best_case_r = (abs(q.tp - q.entry) - q.cw * q.entry) / abs(q.entry - q.stop)
            if sl:
                px = min(op, q.stop) if long else max(op, q.stop)
                close(q, t, "SL", px)
            elif tp and (k not in new or ((op <= q.entry or last >= q.tp) if long else (op >= q.entry or last <= q.tp))):
                close(q, t, "TP1", q.tp)
            elif force_flat:
                close(q, t, "session_flat", last)
            else:
                continue
            del self.open[k]

    def reconcile(self, res, t, baseline_eligible, box_id):
        box_id=str(box_id or "")
        changed_id=self.variant=="structure" and self.last_box!=box_id
        if changed_id:
            for q in self.work.values():
                q.result="box_changed"
                q.exit=t
            self.work.clear()
            self.used.clear()
            self.currently_eligible=False
        self.last_box=box_id
        candidates = {(side,p["range_tier"]):p for side,plans in (res.get("plans",{}) if res.get("outcome")=="trade" else {}).items() for p in plans}
        if candidates and not self.currently_eligible:
            self.episode += 1
        self.currently_eligible = bool(candidates)
        d = clock(t)[:10]
        self.stats["decisions"] += 1
        self.daily[d]["decisions"] += 1
        if candidates:
            self.stats["eligible"] += 1
            self.daily[d]["eligible"] += 1
            if box_id:
                self.id_seen.add(box_id)
        height = float((res.get("range") or {}).get("height") or 0)
        # Retain guards for quoted scale: no refresh inside 10% of current box height.
        for k,q in list(self.work.items()):
            p=candidates.get(k)
            if p is None or abs(q.entry-float(p["entry_price"]))>cycle.RANGE_REPRICE_FRAC*height+1e-12:
                q.result="cancel" if p is None else "reprice"
                q.exit=t
                del self.work[k]
        for k in list(self.used):
            if k not in candidates or abs(self.used[k]-float(candidates[k]["entry_price"]))>cycle.RANGE_REPRICE_FRAC*height+1e-12:
                del self.used[k]
        for k,p in candidates.items():
            if k in self.work or k in self.open or k in self.used:
                continue
            q = Ticket(self.symbol,self.variant,*k,self.episode,t,float(p["entry_price"]),float(p["stop_loss_price"]),float(p["take_profit_price"]),float(p["cost_win_pct"]),float(p["cost_loss_pct"]),bool(baseline_eligible),str(box_id or ""))
            self.work[k]=q
            self.used[k]=q.entry
            self.all.append(q)
    def finish(self):
        for q in self.work.values(): q.result="pending_at_end"
        for q in self.open.values(): q.result="open_at_end"

def load_rows(symbol):
    f=DATA/f"{symbol}-USDT-SWAP_5m.jsonl.gz"
    with gzip.open(f,"rt",encoding="utf-8") as h:
        rows=[(int(x[0]),*map(float,x[1:6])) for x in map(json.loads,h)]
    assert all(b[0]-a[0]==MS for a,b in zip(rows,rows[1:])),symbol
    return rows

def run_symbol(symbol,variants,start,end,out):
    is_stock = symbol in STOCK
    rows = load_rows(symbol)
    native=[normalize_kline_bar(KlineBar(seq=0,ts_open=r[0],open=r[1],high=r[2],low=r[3],close=r[4],volume=r[5],closed=True)) for r in rows]
    tick=json.loads(META.read_text(encoding="utf-8"))["meta"][symbol+"-USDT-SWAP"]["tick_sz"]
    structure_update = None
    if "structure" in variants:
        from range_structure import update_structure
        structure_update = update_structure
    structure = None
    confirmed_at={}
    first_aligned={}
    ended={}
    prev_id=None
    books={v:Book(symbol,v) for v in variants}
    assert rules.RANGE_LOOKBACK==60, "This comparison requires the fixed-60 production baseline"
    wait={"outcome":"wait","plans":{}}
    for i,r in enumerate(rows):
        t=r[0]+MS
        if t>end:break
        if structure_update:
            structure=structure_update(structure,[native[i]],tick=tick)
            active_id=structure.get("id") if structure.get("status") in ("confirmed","suspended") else None
            if prev_id and active_id!=prev_id:
                ended[prev_id]=t
            if active_id and structure.get("status")=="confirmed":
                confirmed_at.setdefault(active_id,t)
            prev_id=active_id
        if t<start:continue
        assert i>=210
        dt=datetime.fromtimestamp(t/1000,timezone.utc)
        eligible_time=not is_stock or cycle.range_entries_allowed(dt)
        force_flat=is_stock and cycle.range_flatten_due(dt)
        for book in books.values():
            book.observe(r,t,force_flat)
        a=b=wait
        if eligible_time:
            frame=build_analysis_frame(native[max(0,i-219):i+1][::-1],160,symbol,"5m",now_ms=t)
            assert frame.bars[0].ts_open==r[0]
            a=rules.decide_range(frame,tick)
            if structure_update:
                b=rules.decide_range(frame,tick,structure=structure)
                # Post-hoc alignment diagnostic only; never consulted by either order book.
                if active_id and a.get("outcome")=="trade":
                    fixed_box=a.get("range") or {}
                    width=structure["high"]-structure["low"]
                    tolerance=cycle.RANGE_REPRICE_FRAC*width
                    if (abs(fixed_box["high"]-structure["high"])<=tolerance+1e-12
                            and abs(fixed_box["low"]-structure["low"])<=tolerance+1e-12):
                        for side,plans in a["plans"].items():
                            for plan in plans:
                                first_aligned.setdefault((active_id,side,plan["range_tier"]),t)
        for key,book in books.items():
            res=a if key=="fixed60" else b
            book.reconcile(res,t,a.get("outcome")=="trade",structure.get("id") if key=="structure" else "")
            book.stats["session_eligible"]+=bool(eligible_time)
    result={}
    for key,book in books.items():
        book.finish()
        if key=="structure":
            for q in book.all:
                if q.baseline_eligible:
                    q.alignment_status="baseline_has_plan_at_issue"
                    continue
                when=first_aligned.get((q.box_id,q.side,q.tier),0)
                q.later_fixed_first_at=when
                if confirmed_at.get(q.box_id,0)<start:
                    q.alignment_status="left_censored"
                elif when>q.placed:
                    q.alignment_status="later_matching_fixed"
                elif when:
                    q.alignment_status="fixed_matched_before"
                elif q.box_id in ended:
                    q.alignment_status="no_matching_fixed_before_invalidation"
                else:
                    q.alignment_status="right_censored"
        assert sum(q.fill>0 for q in book.all)==sum(q.result in ("TP1","SL","session_flat","open_at_end") for q in book.all)
        result[key]=dict(stats=book.stats,episodes=book.episode,unique_boxes=len(book.id_seen),daily=dict(book.daily),tickets=[vars(q) for q in book.all])
    with gzip.open(Path(out)/(symbol+".json.gz"),"wt",encoding="utf-8") as fp:
        json.dump(result,fp,ensure_ascii=False,separators=(",",":"))
    return symbol,{key:(book.episode,len(book.all)) for key,book in books.items()}

def tally(tickets):
    closed=[q for q in tickets if q["net_r"] is not None]
    pnl=[q["net_r"] for q in closed]
    outcomes=Counter(q["result"] for q in tickets)
    optimistic=sum(max(q["net_r"], q["best_case_r"]) if q["best_case_r"] is not None else q["net_r"] for q in closed)
    return {"placed":len(tickets),"filled":sum(q["fill"]>0 for q in tickets),"closed":len(closed),"TP1":outcomes["TP1"],"SL":outcomes["SL"],"session_flat":outcomes["session_flat"],"canceled":outcomes["cancel"]+outcomes["reprice"]+outcomes["box_changed"],"unfilled_end":outcomes["pending_at_end"],"open_end":outcomes["open_at_end"],"ambiguous_fills_or_exits":sum(q["ambiguous"] for q in tickets),"ambiguous_first_fill_tickets":sum(q["tie_first"] for q in tickets),"net_r":round(sum(pnl),3),"favorable_bar_order_net_r_existing_tickets":round(optimistic,3),"mean_r":round(sum(pnl)/len(pnl),4) if pnl else None,"gross_r":round(sum(q["gross_r"] for q in closed),3),"net_positive":sum(r>0 for r in pnl)}


def first_by_box(tickets):
    by_box=defaultdict(list)
    for q in tickets:
        if q["fill"] and q["box_id"]:
            by_box[q["symbol"],q["box_id"]].append(q)
    unique=[]
    tied=Counter()
    for group in by_box.values():
        time=min(q["fill"] for q in group)
        first=[q for q in group if q["fill"]==time]
        if len(first)==1:
            unique.append(first[0])
        else:
            outcomes=set(q["result"] for q in first)
            tied[next(iter(outcomes)) if len(outcomes)==1 else "mixed"]+=1
    return {"filled_box_ids":len(by_box),"unambiguous_first_ticket":tally(unique),
            "first_timestamp_tied_box_ids":dict(tied)}

def aggregate(out,syms,start,end):
    acc=defaultdict(list); counters=defaultdict(Counter);daily=defaultdict(Counter)
    for sym in syms:
        with gzip.open(out/(sym+".json.gz"),"rt",encoding="utf-8") as h: data=json.load(h)
        for v,d in data.items():
            market="stock" if sym in STOCK else "crypto"
            counters[market,v].update(d["stats"])
            counters[market,v].update(episodes=d["episodes"],unique_structural_boxes=d["unique_boxes"])
            for day,stat in d["daily"].items():
                daily[market,v,day].update(stat)
            acc[market,v].extend(d["tickets"])
    report={}
    for (m,v),qs in acc.items():
        half=(start+end)//2
        seg={"all":qs,"first_fill_unambiguous":[q for q in qs if q["first_fill"]],"baseline_no_trade_at_issue":[q for q in qs if not q["baseline_eligible"]],"first_half":[q for q in qs if q["placed"]<half],"second_half":[q for q in qs if q["placed"]>=half],"inner":[q for q in qs if q["tier"]=="inner"],"edge":[q for q in qs if q["tier"]=="edge"]}
        seg["no_bar_ambiguity"]=[q for q in qs if not q["ambiguous"]]
        if v=="structure":
            early_edges=[q for q in qs if q["tier"]=="edge" and not q["baseline_eligible"]]
            seg["edge_baseline_no_trade_at_issue"]=early_edges
            first={}
            for q in sorted((q for q in early_edges if q["fill"]),key=lambda q:q["fill"]):
                first.setdefault((q["symbol"],q["box_id"],q["side"]),q)
            seg["first_filled_early_edge_per_box_side"]=list(first.values())
            for label in ("later_matching_fixed","no_matching_fixed_before_invalidation","left_censored","right_censored","fixed_matched_before"):
                seg[label]=[q for q in qs if q["alignment_status"]==label]
                seg["edge_"+label]=[q for q in seg[label] if q["tier"]=="edge"]
        report[m+"_"+v]={"decisions":dict(counters[m,v]),"groups":{k:tally(o) for k,o in seg.items()},"daily_decisions":{d:c for (market,variant,d),c in daily.items() if (market,variant)==(m,v)}}
        if v=="structure":
            report[m+"_"+v]["first_by_structure_id"]=first_by_box(qs)
            report[m+"_"+v]["first_edge_by_structure_id"]=first_by_box(seg["edge"])
            report[m+"_"+v]["first_strictly_early_edge_by_structure_id"]=first_by_box(seg["edge_later_matching_fixed"])
    (out/"summary.json").write_text(json.dumps({"start_cn":clock(start),"end_cn":clock(end),"symbols":syms,"results":report},ensure_ascii=False,indent=2),encoding="utf-8")
    ledger=[q for qs in acc.values() for q in qs]
    with (out/"tickets.csv").open("w",encoding="utf-8-sig",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(Ticket.__dataclass_fields__))
        writer.writeheader()
        writer.writerows(ledger)
    def digest(f):
        return hashlib.sha256(f.read_bytes()).hexdigest()
    source_files = ["brooks_rules.py", "range_structure.py", "range_structure_store.py", "auto_trade_cycle.py",
                    "pa_rules_run.py", "PA_Agent/pa_agent/ai/decision_nodes.py",
                    "PA_Agent/pa_agent/ai/market_features.py", "PA_Agent/pa_agent/ai/kline_features.py",
                    "PA_Agent/pa_agent/data/base.py", "PA_Agent/pa_agent/data/snapshot.py",
                    "PA_Agent/pa_agent/util/trade_metrics.py"]
    source = {name: digest(REPO / name) for name in source_files}
    source[Path(__file__).name] = digest(Path(__file__))
    inputs={p.name:digest(p) for p in [META]+[DATA/f"{s}-USDT-SWAP_5m.jsonl.gz" for s in syms]}
    (out/"audit_manifest.json").write_text(json.dumps({"source_sha256":source,"input_sha256":inputs,"repo":str(REPO),"data":str(DATA),"meta":str(META),"python":sys.version,"base_lookback":rules.RANGE_LOOKBACK,"clock":"bar close; timestamps in milliseconds UTC, display UTC+8","range_reprice_frac":cycle.RANGE_REPRICE_FRAC,"start_ms":start,"end_ms":end},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v["groups"]["all"] for k,v in report.items()},ensure_ascii=False),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__, parents=[path_options])
    parser.add_argument("--variants",default="fixed60,structure")
    parser.add_argument("--symbols",default=",".join(CRYPTO+STOCK))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--last-hours",type=float)
    parser.add_argument("--workers",default=6,type=int)
    args=parser.parse_args()
    start=max(START,END-int(args.last_hours*3600000)) if args.last_hours else START
    syms=args.symbols.split(",");variants=args.variants.split(",")
    assert all(x in ("fixed60","structure") for x in variants)
    if any(s in STOCK for s in syms):
        from zoneinfo import ZoneInfo
        ZoneInfo("America/New_York")   # fail explicitly if stock session rules cannot be applied
    args.out.mkdir(parents=True,exist_ok=True)
    print(f"{clock(start)} -- {clock(END)}; {len(syms)} instruments",flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers,len(syms)),mp_context=multiprocessing.get_context("spawn")) as pool:
        futures=[pool.submit(run_symbol,s,variants,start,END,args.out) for s in syms]
        for f in as_completed(futures): print(f.result(),flush=True)
    aggregate(args.out,syms,start,END)

if __name__=="__main__":
    main()
