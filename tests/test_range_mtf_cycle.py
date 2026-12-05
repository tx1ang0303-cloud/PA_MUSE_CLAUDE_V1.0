"""Offline public market data tests. All calls are instrument-specific."""
import io
import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import urlsplit, parse_qs

from research import range_mtf_cycle as cycle
from research.range_mtf_pool import POOL

END = 1800000300000
SYMBOL = 'NVDA-USDT-SWAP'


def page(tf,end,n,*,symbol):
    step = cycle.STEPS[tf]
    tick = float(POOL[symbol]['tick_size'])
    base = 1000 + list(POOL).index(symbol) * 10
    o,h,l,c = [str(round(tick*(base+offset),8)) for offset in (4,5,0,4)]
    return [[str(t),o,h,l,c,str(step//1000),'0','0','1']
            for t in reversed(range(end-n*step,end,step))]


def collect(fetch, symbol=SYMBOL, end=END):
    return cycle.collect(end, symbol=symbol, fetch=fetch)


class TestRangeMtfCycle(unittest.TestCase):
    def test_public_request(self):
        payload = {'code':'0','data':page('5m',END,1,symbol=SYMBOL)}
        with patch.object(cycle,'urlopen',return_value=io.BytesIO(json.dumps(payload).encode())) as opener:
            self.assertEqual(cycle.fetch_page('5m',END,1,symbol=SYMBOL),payload['data'])
        req, = opener.call_args.args
        self.assertEqual(req.get_method(),'GET')
        self.assertEqual(urlsplit(req.full_url).path,'/api/v5/market/history-candles')
        self.assertEqual(parse_qs(urlsplit(req.full_url).query),
                         dict(instId=[SYMBOL],bar=['5m'],after=[str(END)],limit=['1']))
        self.assertEqual(list(req.headers),['User-agent'])

    def test_all_symbols_use_own_prices_and_ticks(self):
        for sym,info in POOL.items():
            fetch=Mock(side_effect=page)
            obs,secs=collect(fetch,symbol=sym)
            self.assertEqual([c.kwargs for c in fetch.call_args_list],[dict(symbol=sym)]*2)
            self.assertEqual(obs['symbol'],sym)
            self.assertEqual(str(obs['tick_size']),str(info['tick_size']))
            self.assertEqual(obs['micro_status'],{'15s':'ok','1m':'ok'})
            self.assertEqual(obs['sources'],{'5m':'native','15m':'5m','15s':'1s','1m':'1s'})
            self.assertEqual(len(secs),300)
            self.assertAlmostEqual(obs['sides']['long']['quote']-secs[0][3],float(info['tick_size']))
            self.assertEqual(obs['sides']['long']['close_dist_ticks'],4)
            self.assertEqual(obs['source_errors'],{})

    def test_closed_trend_at_all_three_offsets(self):
        for end in (END,END+300000,END+600000):
            obs,_=collect(page,end=end)
            self.assertEqual(obs['asof_ms'],end)
            self.assertEqual(obs['expires_ms'],end+300000)
            trend=obs['inputs']['trend']
            self.assertEqual(len(trend),3)
            self.assertEqual(trend[-1][0]+900000,end//900000*900000)
            self.assertEqual(trend[0][5],900)

    def test_page_sizes_and_cursor(self):
        for mode,ncalls in (('accept',2),('cap',4),('reject',5)):
            def provider(tf,ts,n,*,symbol):
                if n==300 and mode=='reject':
                    raise cycle.DataError('okx_51000')
                return page(tf,ts,min(n,100) if mode=='cap' else n,symbol=symbol)
            fetch=Mock(side_effect=provider)
            obs,secs=collect(fetch)
            self.assertEqual(len(fetch.call_args_list),ncalls)
            self.assertEqual([x[0] for x in secs],list(range(END-300000,END,1000)))
            self.assertEqual(obs['sources']['1m'],'1s')

    def test_missing_source_seconds_use_native_minutes(self):
        for mutation in ('missing','future','duplicate','unconfirmed','ohlc','volume','nan','timeout','off_grid'):
            def fetch(tf,ts,n,*,symbol):
                rows=page(tf,ts,n,symbol=symbol)
                if tf=='1s':
                    if mutation=='missing': rows.pop()
                    if mutation=='future': rows[0][0]=str(END)
                    if mutation=='duplicate': rows[1][0]=rows[0][0]
                    if mutation=='unconfirmed': rows[0][8]='0'
                    if mutation=='ohlc': rows[0][2]='999.99'
                    if mutation=='volume': rows[0][5]='123'
                    if mutation=='nan': rows[0][3]='NaN'
                    if mutation=='off_grid': rows[1][3]=str(float(rows[1][3])+0.001)
                    if mutation=='timeout': raise TimeoutError()
                return rows
            with self.subTest(mutation=mutation):
                obs,secs=collect(fetch)
                self.assertEqual(secs,[])
                self.assertIsNone(obs['sides']['long']['eligible_close_15s'])
                self.assertTrue(obs['sides']['long']['eligible_close_1m'])
                self.assertEqual(obs['sources']['1m'],'native')
                self.assertEqual(len(obs['inputs']['native_1m_fallback']),5)
                self.assertTrue(obs['source_errors'])

    def test_partial_context_distinct_from_rejected_signal(self):
        def fetch(tf,ts,n,*,symbol):
            rows=page(tf,ts,n,symbol=symbol)
            if tf=='1s': raise TimeoutError()
            if tf=='5m': rows.pop()
            if tf=='1m': rows[0][5]='99'
            return rows
        obs,_=collect(fetch)
        self.assertEqual(obs['trend_15m'],'unknown')
        self.assertEqual(obs['sources']['1m'],'missing')
        self.assertIsNone(obs['sides']['long']['eligible_close_1m'])
        self.assertTrue(obs['sides']['long']['eligible_base'])
        self.assertEqual(obs['source_errors']['1m'],'anchor_mismatch')

    def test_unconfirmed_or_empty_anchor(self):
        for field in (0,5,8):
            def fetch(tf,ts,n,*,symbol):
                rows=page(tf,ts,n,symbol=symbol)
                rows[0][field]='0'
                return rows
            with self.assertRaises(cycle.DataError):
                collect(fetch)

    def test_invalid_symbol_or_unclosed_time_blocked_before_io(self):
        fetch=Mock()
        with self.assertRaises(ValueError):
            collect(fetch, symbol='XNVDA')
        with self.assertRaises(cycle.DataError):
            cycle.run_one(SYMBOL,END,fetch=fetch,clock=lambda:END/1000-1)
        fetch.assert_not_called()

    def test_expired_after_collection(self):
        clock=Mock(side_effect=[END/1000+299,END/1000+300])
        with self.assertRaisesRegex(cycle.DataError,"expired_anchor"):
            cycle.run_one(SYMBOL,END,fetch=page,clock=clock)

    def test_record_actual_clock_and_unmodified_journal_directory(self):
        clock=Mock(side_effect=[END/1000+3,END/1000+4.5])
        write=Mock(return_value=True)
        module=SimpleNamespace(write_observation=write)
        with patch.dict(sys.modules,{'research.range_mtf_journal':module}):
            out=cycle.run_one(SYMBOL,END,'here',fetch=page,clock=clock)
        self.assertEqual(out['generated_ms'],END+4500)
        directory, obs, secs=write.call_args.args
        self.assertEqual((directory,obs['symbol'],obs['asof_ms'],len(secs)),('here',SYMBOL,END,300))
        self.assertEqual(write.call_args.kwargs['generated_ms'],END+4500)
        self.assertTrue(out['recorded'])

    def test_empty_first_second_does_not_set_traded_open(self):
        rows=[[0,7,7,7,7,0],[1000,5,6,4,6,3]]
        self.assertEqual(cycle.aggregate(rows,2),[[0,5,6,4,6,3]])
        with self.assertRaises(cycle.DataError):
            cycle.aggregate(rows,3)


if __name__=='__main__':
    unittest.main()
