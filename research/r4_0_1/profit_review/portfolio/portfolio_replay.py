"""Merge prerecorded tickets by time. Standard library, offline. See METHOD.md."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

BJ = timezone(timedelta(hours=8))
STOCKS = "SOXL TQQQ NVDA TSLA PLTR MSTR COIN QQQ".split()
CRYPTO = "ETH LINK BTC SOL XRP AVAX DOGE BNB".split()
GROUPS = {s: "nasdaq" for s in ("SOXL", "TQQQ", "NVDA", "QQQ")}
GROUPS.update({s: "btc_proxy" for s in ("MSTR", "COIN")})
GROUPS.update({s: "majors" for s in ("BTC", "ETH", "SOL")})
START = int(datetime.fromisoformat("2026-11-23T09:35+08:00").timestamp() * 1000)
END = int(datetime.fromisoformat("2026-12-01T19:45+08:00").timestamp() * 1000)
MID = (START + END) // 2
BASE = 500.0
FULL_R = 20.0
HOUR = 3600000
FILL_COLUMNS = ("scenario leverage symbol engine market side tier placed_ms fill_ms exit_ms "
                "net_r gross_r risk_budget_usdt reserved_stop_and_cost_usdt margin_usdt "
                "qty_notional exit_notional_usdt entry_px stop_px exit_px units gross_pnl_usdt "
                "usd_pnl initial_r exit_reason").split()

def num(row, key, default=0.0):
    return float(row.get(key) or default)

def stamp(row, key):
    return int(row.get(key) or 0)

@dataclass
class Ticket:
    id: int
    row: dict
    engine: str
    symbol: str
    market: str
    side: str
    tier: str
    placed: int
    filled: int
    end: int
    resting: bool
    requested_weight: float
    active: bool = False
    opened: bool = False
    units: float = 0.0
    margin: float = 0.0
    risk: float = 0.0
    target: float = 0.0
    entry_px: float = 0.0
    def priority(self):
        # Production executes trend before range; pool order replaces unrecorded cross-symbol scores.
        names = STOCKS if self.market == "stocks" else CRYPTO
        return (self.engine != "trend", self.market != "stocks", names.index(self.symbol),
                self.side != "long", self.tier == "edge", self.id)

def read_tickets(path, engine, variant, offset, excluded, start, finish, arm, bps):
    tickets = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if row["variant"] != variant:
                continue
            if "arm" in row and row["arm"] != arm:
                continue
            if "bps" in row and num(row, "bps") != bps:
                continue
            symbol = row["symbol"]
            if symbol not in STOCKS + CRYPTO:
                raise ValueError(f"unexpected symbol {symbol}")
            market = "stocks" if symbol in STOCKS else "crypto"
            if f"{engine}:{market}" in excluded:
                continue
            fill = stamp(row, "fill")
            t = stamp(row, "placed")
            if not start <= t <= finish:
                raise ValueError(f"ticket outside declared common period: {t}")
            if engine == "trend":
                side = "long" if int(row["sign"]) == 1 else "short"
                end = stamp(row, "end") or finish
                resting = row["kind"] == "exchange"
                weight = num(row, "tier_weight") * num(row, "size", 1)
            else:
                side = row["side"]
                end = stamp(row, "exit") or finish
                resting = True
                weight = 0.25 if row["tier"] == "edge" else 0.5
            if end < t or (fill and not t <= fill <= end):
                raise ValueError(f"invalid event times in {path.name} line {i+2}")
            tickets.append(Ticket(offset+i, row, engine, symbol, market, side, row["tier"],
                                  t, fill, end, resting, weight))
    return tickets

class Book:
    def __init__(self, name, leverage):
        self.name, self.leverage = name, leverage
        self.live = {}
        self.pnl = 0.0
        self.daily = defaultdict(float)
        self.loss_times = defaultdict(list)
        self.fills = []
        self.open_at_end = []
        self.pending_at_end = []
        self.counts = Counter()
        self.peak_margin = self.peak_risk = 0.0
        self.equity_peak = BASE
        self.drawdown = 0.0
        self.drawdown_pct = 0.0

    def day(self, t):
        return datetime.fromtimestamp(t/1000, BJ).date()

    def reserve(self, q, t, px, weight):
        quota = min(1000.0, max(250.0, BASE+self.pnl))
        daily_limit = min(quota, BASE)*0.18 + max(0,quota-BASE)*0.10
        risk_used = sum(v.risk for v in self.live.values() if v.id != q.id)
        margin_used = sum(v.margin for v in self.live.values() if v.id != q.id)
        left = daily_limit - max(0.0, -self.daily[self.day(t)]) - risk_used
        target = quota * 0.04 * weight
        risk = min(target, left)
        if risk <= 0:
            self.counts["risk_block"] += 1
            return False
        entry, stop = num(q.row,"entry"), num(q.row,"stop")
        ref = max(entry, px) if q.side == "long" else min(entry, px)
        loss_distance = abs(ref-stop)/ref + num(q.row,"cl")
        planned = risk / (self.leverage*loss_distance)
        available = min(200.0, quota-margin_used, max(0.0,BASE+self.pnl-margin_used))
        if available + 1e-9 < min(5.0, planned) or px <= 0:
            self.counts["margin_block"] += 1
            return False
        q.margin = min(available, planned)
        q.risk = q.margin * self.leverage * loss_distance
        q.target = target
        q.units = q.margin*self.leverage/px
        q.entry_px = px
        self.peak_margin = max(self.peak_margin, margin_used+q.margin)
        self.peak_risk = max(self.peak_risk, risk_used+q.risk)
        return True

    def request(self, q, t):
        pool = [v for v in self.live.values() if v.market == q.market]
        same = [v for v in pool if v.symbol == q.symbol]
        if any(v.engine != q.engine for v in same) or (q.engine == "trend" and same):
            self.counts["same_symbol_block"] += 1
            return
        if q.engine == "range" and any(v.opened and v.side == q.side for v in same):
            self.counts["range_held_side_block"] += 1
            return
        symbols = {v.symbol for v in pool}
        group = GROUPS.get(q.symbol)
        if q.symbol not in symbols and group and sum(GROUPS.get(s)==group for s in symbols) >= (2 if group=="majors" else 1):
            self.counts["correlation_block"] += 1
            return
        if q.symbol not in symbols and len(symbols) >= 5:
            self.counts["market_cap_block"] += 1
            return
        ranges = {v.symbol for v in pool if v.engine=="range"}
        if q.engine=="range" and q.symbol not in ranges and len(ranges)>=3:
            self.counts["range_market_cap_block"] += 1
            return
        recent = sum(0 <= t-x < 2*HOUR for x in self.loss_times[q.symbol])
        if recent >= (1 if q.engine=="range" else 2):
            self.counts["loss_cooldown_block"] += 1
            return
        if q.resting and not self.reserve(q,t,num(q.row,"entry"),q.requested_weight):
            return
        q.active = True
        self.live[q.id] = q
        self.counts["accepted_tickets"] += 1

    def fill(self, q, t):
        if not q.active:
            return
        px = num(q.row,"fill_px") or num(q.row,"entry")
        if not q.resting:
            w = num(q.row,"weight",q.requested_weight)
            if not self.reserve(q,t,px,w):
                self.remove(q)
                return
        else:
            # Fixed contracts from placed resting order, even for an adverse gap on the trigger.
            q.entry_px = px
        q.opened = True
        self.counts["filled_tickets"] += 1

    def remove(self, q):
        q.active = False
        self.live.pop(q.id,None)

    def finish(self, q, t):
        if not q.active:
            return
        raw = q.row
        if q.opened and raw.get("net_r") not in (None,""):
            stop = num(raw,"stop")
            net, gross = num(raw,"net_r"), num(raw,"gross_r")
            distance = abs(q.entry_px-stop)
            pnl = q.units * distance * net
            signed = 1 if q.side=="long" else -1
            exit_px = q.entry_px + signed*gross*distance
            self.pnl += pnl
            self.daily[self.day(t)] += pnl
            self.equity_peak = max(self.equity_peak, BASE+self.pnl)
            self.drawdown = max(self.drawdown,self.equity_peak-(BASE+self.pnl))
            self.drawdown_pct = max(self.drawdown_pct,100*(1-(BASE+self.pnl)/self.equity_peak))
            if pnl<0:
                self.loss_times[q.symbol].append(t)
            self.fills.append(dict(scenario=self.name,leverage=self.leverage,symbol=q.symbol,
                engine=q.engine,market=q.market,side=q.side,tier=q.tier,placed_ms=q.placed,
                fill_ms=q.filled,exit_ms=t,net_r=net,gross_r=gross,risk_budget_usdt=q.target,
                reserved_stop_and_cost_usdt=q.risk,margin_usdt=q.margin,
                qty_notional=q.units*q.entry_px,exit_notional_usdt=q.units*exit_px,
                entry_px=q.entry_px,stop_px=stop,exit_px=exit_px,units=q.units,
                gross_pnl_usdt=q.units*distance*gross,usd_pnl=pnl,initial_r=pnl/FULL_R,
                exit_reason=raw.get("status") or raw.get("result")))
        elif q.opened:
            self.open_at_end.append(dict(symbol=q.symbol,engine=q.engine,side=q.side,tier=q.tier,
                placed_ms=q.placed,fill_ms=q.filled,cutoff_ms=t,entry_px=q.entry_px,
                stop_px=num(raw,"stop"),units=q.units,margin_usdt=q.margin,stop_risk_usdt=q.risk))
        elif (raw.get("result") or raw.get("status")) in ("pending_at_end","pending","open_pending"):
            self.pending_at_end.append(dict(symbol=q.symbol,engine=q.engine,side=q.side,tier=q.tier,
                placed_ms=q.placed,cutoff_ms=t,units=q.units,margin_usdt=q.margin))
        self.remove(q)

    def stats(self, mid, cutoff):
        def part(rows):
            p = sum(r["usd_pnl"] for r in rows)
            return dict(closed=len(rows),positive=sum(r["usd_pnl"]>0 for r in rows),
                        gross_usdt=round(sum(r["gross_pnl_usdt"] for r in rows),5),
                        net_initial_r=round(p/FULL_R,5),net_usdt=round(p,5),
                        net_pct_initial_capital=round(100*p/BASE,5))
        return dict(total=part(self.fills),first_half=part([r for r in self.fills if r["exit_ms"]<mid]),
            second_half=part([r for r in self.fills if r["exit_ms"]>=mid]),
            extension_new=part([r for r in self.fills if r["placed_ms"]>cutoff]),
            extension_carry=part([r for r in self.fills if r["placed_ms"]<=cutoff<r["exit_ms"]]),
            by_engine={e:part([r for r in self.fills if r["engine"]==e]) for e in ("range","trend")},
            peak_reserved_margin=round(self.peak_margin,4),peak_stop_risk=round(self.peak_risk,4),
            closed_drawdown_usdt=round(self.drawdown,4),open_at_end=self.open_at_end,
            max_closed_drawdown_pct=round(self.drawdown_pct,5),
            pending_at_end=self.pending_at_end,events=dict(self.counts))

def play(tickets, book):
    events=defaultdict(lambda: {"requests":[],"fills":[],"ends":[]})
    for q in tickets:
        events[q.placed]["requests"].append(q)
        if q.filled: events[q.filled]["fills"].append(q)
        events[q.end]["ends"].append(q)
    for t, batch in sorted(events.items()):
        # Bar excursions and preexisting expiries precede fresh signals based on that bar's close.
        for q in sorted(batch["fills"],key=Ticket.priority):
            if q.placed<t: book.fill(q,t)
        for q in sorted(batch["ends"],key=Ticket.priority):
            if q.placed<t: book.finish(q,t)
        for q in sorted(batch["requests"],key=Ticket.priority):
            book.request(q,t)
            if q.filled == t: book.fill(q,t)
            if q.end == t: book.finish(q,t)
    if book.live: raise AssertionError("ticket remained after input end")
    return book

def parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case",action="append",nargs=5,metavar=("NAME","TREND_CSV","TREND_VARIANT","RANGE_CSV","RANGE_VARIANT"),required=True)
    p.add_argument("--leverage",nargs="+",type=float,default=[5,10,20])
    p.add_argument("--start-ms",type=int,default=START)
    p.add_argument("--end-ms",type=int,default=END)
    p.add_argument("--split-ms",type=int,default=MID)
    p.add_argument("--extension-after-ms",type=int,default=END)
    p.add_argument("--arm",default="base",help="Required arm for extended multi-arm per-ticket inputs")
    p.add_argument("--bps",type=float,default=0.0,help="Use pre-replayed cost arm when ticket CSV has bps")
    p.add_argument("--exclude",nargs="*",default=[],choices=["range:stocks","range:crypto","trend:stocks","trend:crypto"])
    p.add_argument("--output",type=Path,required=True)
    return p.parse_args()

def main():
    a=parse()
    a.output.mkdir(parents=True,exist_ok=True)
    if not a.start_ms < a.split_ms < a.end_ms: raise ValueError("split must lie inside declared bounds")
    result={"period_ms":[a.start_ms,a.split_ms,a.end_ms],"half_by":"realized exit time",
            "extension_after_ms":a.extension_after_ms,
            "initial_paper_equity_usdt":BASE,"initial_r_usdt":FULL_R,"excluded":a.exclude,"sources":{},"scenarios":{}}
    all_fills=[]
    for name,tp,tv,rp,rv in a.case:
        case=result["scenarios"][name]={}
        for f in (tp,rp):
            path=Path(f)
            result["sources"][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        for lev in a.leverage:
            if lev<=0: raise ValueError("Leverage must be positive")
            trend=read_tickets(Path(tp),"trend",tv,0,a.exclude,a.start_ms,a.end_ms,a.arm,a.bps)
            range_q=read_tickets(Path(rp),"range",rv,len(trend)+100000,a.exclude,a.start_ms,a.end_ms,a.arm,a.bps)
            if not trend and not a.exclude: raise ValueError("trend variant empty or arm mismatch")
            if not range_q and not a.exclude: raise ValueError("range variant empty or arm mismatch")
            b=play(trend+range_q,Book(name,lev))
            case[str(lev)]=b.stats(a.split_ms,a.extension_after_ms)
            case[str(lev)]["source_tickets_by_engine"]={"trend":len(trend),"range":len(range_q)}
            all_fills.extend(b.fills)
    (a.output/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    with (a.output/"fills.csv").open("w",encoding="utf8",newline="") as h:
        w=csv.DictWriter(h,fieldnames=FILL_COLUMNS)
        w.writeheader()
        w.writerows(all_fills)

if __name__=="__main__":
    main()
