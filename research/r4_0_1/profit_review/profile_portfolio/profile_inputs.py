"""Read-only local market data and frozen rules used by the event replay."""
import argparse
import gzip
import json
import sys
from datetime import datetime,timezone
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
cli=argparse.ArgumentParser(description=__doc__)
cli.add_argument("--repo",type=Path,help="Local checkout with the frozen range rules")
cli.add_argument("--data",type=Path,default=PARENT/"consolidated_history")
cli.add_argument("--meta",type=Path,default=HERE/"instrument_contracts.json")
cli.add_argument("--signals",type=Path,default=HERE/"desired.jsonl.gz")
cli.add_argument("--runner-events",type=Path,default=HERE/"runner_events.jsonl")
cli.add_argument("--output","--out",dest="output",type=Path,required=True)
cli.add_argument("--tz-wheel-dir",type=Path,help="Optional local tzdata wheel directory on Windows")
args=cli.parse_args()
if args.repo is None:
    candidates=[x for parent in HERE.parents for x in (parent,parent/"repo") if (x/"brooks_rules.py").is_file()]
    if not candidates:
        cli.error("Specify --repo pointing to the frozen source checkout")
    args.repo=candidates[0]
sys.path[:0]=[str(args.repo.resolve()),str((args.repo/"PA_Agent").resolve())]
if args.tz_wheel_dir:
    sys.path.extend(str(p) for p in args.tz_wheel_dir.glob("tzdata*.whl"))
import pa_headless_run
import auto_trade_cycle as cycle
import brooks_rules as rules
import trade_guard as guard
from pa_agent_bridge_live_soxl import split_tps,sl_legs

MS=300000
STOCK=set("SOXL TQQQ NVDA TSLA PLTR COIN MSTR QQQ".split())
TICKS=json.loads(args.meta.read_text(encoding="utf8"))["meta"]


@lru_cache(None)
def candles(group,sym):
    if group!="range":
        raise ValueError(group)
    with gzip.open(args.data/(sym+"-USDT-SWAP_5m.jsonl.gz"),"rt",encoding="utf8") as f:
        bars=[(int(a[0]),*map(float,a[1:5])) for a in map(json.loads,f)]
    assert all(b[0]-a[0]==MS for a,b in zip(bars,bars[1:]))
    return [a[0] for a in bars],bars


@lru_cache(None)
def stock_flat(group,system,at):
    assert group==system=="range"
    return cycle.range_flatten_due(datetime.fromtimestamp(at/1000,timezone.utc))
