"""Read-only range observation for a single instrument at a 5m close. Only the explicit journal writes files."""
import json
import math
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .range_mtf import observe_mtf
from .range_mtf_pool import instrument, ticks

URL = 'https://www.okx.com/api/v5/market/history-candles'
STEPS = {'1s': 1000, '1m': 60000, '5m': 300000, '15m': 900000}
FIVE = STEPS['5m']
SOXL = 'SOXL-USDT-SWAP'


class DataError(ValueError):
    """Safe for CLI output, with no server message or proxy details."""


def fetch_page(tf, end, count, *, symbol):
    instrument(symbol)
    query = urlencode(dict(instId=symbol, bar=tf, after=end, limit=count))
    req = Request(URL + '?' + query, headers={'User-Agent': 'Mozilla/5.0'})
    with urlopen(req, timeout=12) as f:
        response = json.loads(f.read(128000))
    code = str(response.get('code'))
    if code != '0':
        raise DataError('okx_' + (code if code.isdigit() and len(code) < 8 else 'error'))
    return response['data']


def _decode(raw, tf, end, count, symbol):
    tick = instrument(symbol)["tick_size"]
    step = STEPS[tf]
    expected = list(range(end-count*step, end, step))
    rows = []
    for r in raw:
        if len(r) < 9 or str(r[8]) != '1':
            raise DataError('unconfirmed')
        ts = int(str(r[0]))
        o, h, l, c, v = map(float, r[1:6])
        if not all(map(math.isfinite, (o,h,l,c,v))) or not (
            0 < l <= min(o,c) <= max(o,c) <= h and v >= 0
        ):
            raise DataError('bad_ohlcv')
        try:
            for price in r[1:5]:
                ticks(price, tick)
        except ValueError as e:
            raise DataError('invalid_price_grid') from e
        rows.append([ts, o, h, l, c, v])
    rows.sort()
    if [r[0] for r in rows] != expected:
        raise DataError('incomplete_window')
    return rows


def aggregate(rows, size):
    """Complete contiguous input only. Ignore zero-trade placeholders if trades exist."""
    if not rows or size < 1 or len(rows) % size:
        raise DataError('incomplete_bucket')
    step = rows[1][0] - rows[0][0] if len(rows) > 1 else 1000
    if step <= 0 or rows[0][0] % (size*step) or any(
        b[0]-a[0] != step for a,b in zip(rows,rows[1:])
    ):
        raise DataError('unaligned_bucket')
    result = []
    for i in range(0, len(rows), size):
        bucket = rows[i:i+size]
        bars = [r for r in bucket if r[5] > 0] or bucket
        result.append([bucket[0][0], bars[0][1], max(r[2] for r in bars),
                       min(r[3] for r in bars), bars[-1][4], math.fsum(r[5] for r in bars)])
    return result


def _same(a, b):
    return a[:5] == b[:5] and math.isclose(a[5], b[5], rel_tol=1e-10, abs_tol=1e-8)


def _matches(rows, anchor):
    if not rows:
        return False
    combined = aggregate(rows, len(rows))[0]
    return _same(combined, anchor)


def safe_error(e):
    if isinstance(e, DataError):
        return str(e)
    if isinstance(e, HTTPError):
        return 'http_' + str(e.code)
    if isinstance(e, URLError):
        return 'network_' + type(e.reason).__name__
    return type(e).__name__


def _seconds(fetch, symbol, end):
    # Request the whole window. Some regional endpoints allow only 100 rows.
    try:
        raw = fetch('1s', end, 300, symbol=symbol)
    except (DataError, HTTPError) as exc:
        if safe_error(exc) not in {'http_400','okx_51000'}:
            raise
        raw = fetch('1s', end, 100, symbol=symbol)
    if len(raw) != 100:
        return _decode(raw,'1s',end,300,symbol)
    rows = _decode(raw,'1s',end,100,symbol)
    for offset in (100000,200000):
        stop = end-offset
        rows = _decode(fetch('1s',stop,100,symbol=symbol),'1s',stop,100,symbol) + rows
    return rows


def _soxl_trend(raw, count, asof, minute, fast):
    # Isolate the optional experiment from the original 16-contract observer.
    result = {'status': 'unavailable', '1m': None, '15s': None}
    try:
        from .soxl_trend import detect
        five = _decode(raw, '5m', asof, count, SOXL)

        def cents(rows):
            return [(row[0], *(ticks(x, '0.01') for x in row[1:5]), row[5]) for row in rows]

        fifteen = cents(aggregate(five[:60], 3))
        five = cents(five)
        for key, step, rows in (('1m',60,minute), ('15s',15,fast)):
            if rows:
                result[key] = detect(five, fifteen, cents(rows), asof_ms=asof, confirm_seconds=step)
        result['status'] = 'ok' if fast and minute else ('partial' if minute else 'unavailable')
    except Exception as exc:
        return dict(status='unavailable', error=safe_error(exc), **{'1m':None, '15s':None})
    return result


def collect(asof_ms, *, symbol, fetch=fetch_page):
    """One complete 5m anchor. The caller owns the clock and global rate limit."""
    instrument(symbol)
    if type(asof_ms) is not int or not 10**12 <= asof_ms < 10**13 or asof_ms % FIVE:
        raise DataError('unaligned_clock')
    # End of trend history is the latest completed 15m candle. The last
    # zero, one or two extra 5m bars include the anchor at non-quarter closes.
    count = 9 + (asof_ms // FIVE) % 3
    request = count + (51 if symbol == SOXL else 0)
    errors = {}
    try:
        raw = fetch('5m',asof_ms,request,symbol=symbol)
        exact = [r for r in raw if str(r[0]) == str(asof_ms-FIVE)]
        anchor = _decode(exact,'5m',asof_ms,1,symbol)[0]
    except Exception as e:
        raise DataError('missing_anchor_5m_' + safe_error(e)) from e
    if anchor[5] == 0:
        raise DataError('no_anchor_trades')
    bars = None
    try:
        recent = raw
        if symbol == SOXL:
            stamps = {str(t) for t in range(asof_ms-count*FIVE, asof_ms, FIVE)}
            recent = [r for r in raw if str(r[0]) in stamps]
        bars = _decode(recent,'5m',asof_ms,count,symbol)
        trend = aggregate(bars[:9],3)
    except Exception as e:
        errors['15m'] = safe_error(e)
        trend = None
    native = None
    try:
        seconds = _seconds(fetch,symbol,asof_ms)
        if not _matches(seconds,anchor):
            raise DataError('anchor_mismatch')
    except Exception as e:
        errors['1s'] = safe_error(e)
        seconds = []
        try:
            native = _decode(fetch('1m',asof_ms,5,symbol=symbol),'1m',asof_ms,5,symbol)
            if not _matches(native,anchor):
                raise DataError('anchor_mismatch')
        except Exception as bad:
            errors['1m'] = safe_error(bad)
            native = None
    bars15 = aggregate(seconds,15) if seconds else None
    bars1 = aggregate(seconds,60) if seconds else native
    obs = observe_mtf(anchor,trend,bars_15s=bars15,bars_1m=bars1,asof_ms=asof_ms,symbol=symbol)
    obs['sources'] = {'5m':'native', '15m':'5m' if trend else 'missing',
                      '15s':'1s' if seconds else 'missing',
                      '1m':'1s' if seconds else 'native' if native else 'missing'}
    obs['source_errors'] = errors
    obs['inputs'] = {'anchor':anchor, 'trend':trend, 'native_1m_fallback':native}
    if symbol == SOXL:
        obs['inputs']['five'] = bars
        obs['soxl_trend'] = _soxl_trend(raw, request, asof_ms, bars1, bars15)
    return obs, seconds


def run_one(symbol, asof_ms, directory=None, *, fetch=fetch_page, clock=time.time):
    if int(clock()*1000) < asof_ms:
        raise DataError('unclosed_anchor')
    obs, seconds = collect(asof_ms, symbol=symbol, fetch=fetch)
    generated = int(clock()*1000)
    if generated < asof_ms:
        raise DataError('invalid_generated_time')
    if generated >= asof_ms + FIVE:
        raise DataError('expired_anchor')
    extra = {'generated_ms':generated}
    if directory is not None:
        from .range_mtf_journal import write_observation
        extra['recorded'] = write_observation(directory,obs,seconds,generated_ms=generated)
    return dict(obs,**extra)
