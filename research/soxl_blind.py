"""Export an offline SOXL blind review from the read-only public range journal."""
import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
import time

from .range_mtf import _window, observe_mtf
from .range_mtf_cycle import SOXL, FIVE, _matches, aggregate
from .range_mtf_journal import read_observations, _valid_seconds

FIFTEEN = FIVE * 3
DAY = 86_400_000
# The longest chart looks back 55m. Leave an additional gap between cases.
GAP = 90 * 60_000


def _chart(raw, stop, step, n):
    bars = _window(raw, stop, step, n, '0.01')
    return [[r[0], *b[:4], b.traded] for r, b in zip(raw, bars)]


def make_card(rec, history=()):
    """Build an allowlisted illustration exclusively from inputs at one decision."""
    obs = rec['observation']
    t, g = rec['asof_ms'], rec['generated_ms']
    if (rec['symbol'] != SOXL or obs['symbol'] != SOXL or obs['asof_ms'] != t
            or type(t) is not int or t % FIVE or type(g) is not int
            or not t <= g < t + FIVE or obs['expires_ms'] != t + FIVE):
        raise ValueError('invalid observation boundary')
    inp = obs['inputs']
    anchor, trend = inp['anchor'], inp['trend']
    if not trend:
        return
    n = 9 + (t // FIVE) % 3
    # Older archives saved only the last 5m. Rebuild from earlier journal rows.
    five = inp.get('five')
    if five is None:
        five = (list(history)+[anchor])[-n:]
        if len(five) != n or [r[0] for r in five] != list(range(t-n*FIVE,t,FIVE)):
            return
    charts = {'5m':_chart(five,t,FIVE,n), '15m':_chart(trend,t//FIFTEEN*FIFTEEN,FIFTEEN,3)}
    if (five[-1]!=anchor or charts['15m']!=_chart(aggregate(five[:9],3),t//FIFTEEN*FIFTEEN,FIFTEEN,3)):
        raise ValueError('chart context differs from decision inputs')
    seconds = rec['seconds']
    _valid_seconds(seconds, t, '0.01')
    fast = aggregate(seconds,15) if seconds else None
    minute = aggregate(seconds,60) if seconds else inp.get('native_1m_fallback')
    if not minute:
        return
    charts['1m'] = _chart(minute,t,60_000,5)
    if not _matches(minute,anchor):
        raise ValueError('micro window differs from anchor')
    if fast:
        charts['15s'] = _chart(fast,t,15_000,20)
    computed = observe_mtf(anchor,trend,fast,minute,asof_ms=t,symbol=SOXL)
    if computed['sides'] != obs['sides']:
        raise ValueError('recorded candidate does not match its inputs')
    sides = [s for s,v in computed['sides'].items()
             if v['eligible_close_15s'] or v['eligible_close_1m']]
    if not sides:
        return
    # Keep one side per anchor without giving systematic priority to long.
    side = sides[sha256(str(t).encode()).digest()[0] % len(sides)]
    return dict(id=f'range_close_v1:{SOXL}:{t}:{side}', symbol=SOXL, side=side,
                asof_ms=t, generated_ms=g, quote=computed['sides'][side]['quote'], charts=charts)


def cards(records, *, now_ms, limit=24):
    if type(limit) is not int or not 1 <= limit <= 60:
        raise ValueError('limit must be between 1 and 60')
    history = deque(maxlen=10)
    result = deque(maxlen=limit)
    prev = 0
    for rec in records:
        t = rec['asof_ms']
        if t <= prev or rec['generated_ms'] > now_ms:
            raise ValueError('out-of-order or future observation')
        prev = t
        if t < now_ms - 30*DAY:
            continue
        if rec['symbol'] != SOXL or not t <= rec['generated_ms'] < t + FIVE:
            raise ValueError('invalid historical record')
        if not result or t-result[-1]['asof_ms']>=GAP:
            card = make_card(rec,history)
            if card:
                result.append(card)
        history.append(rec['observation']['inputs']['anchor'])
    return list(result)


def render(records, *, now_ms, limit=24):
    selected = cards(records,now_ms=now_ms,limit=limit)
    if not selected:
        raise ValueError('no candidates with complete chart context in last 30 days')
    template = Path(__file__).with_name('soxl_blind.html').read_text(encoding='utf8')
    data = json.dumps(selected,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return template.replace('/*CARDS*/[]',data), len(selected)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--journal',required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--limit',type=int,default=24)
    args = ap.parse_args(argv)
    now = time.time_ns()//1_000_000
    rows = read_observations(args.journal,SOXL,since_ms=now-30*DAY,until_ms=now+1)
    try:
        page, n = render(rows,now_ms=now,limit=args.limit)
        with args.output.open('x',encoding='utf8') as f:
            f.write(page)
    except (OSError, ValueError, KeyError) as e:
        ap.error(str(e))
    print(f'{n} cards written to {args.output}')


if __name__ == '__main__':
    main()
