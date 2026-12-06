"""No network, account, or external frontend dependencies."""
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from research import range_mtf_cycle as cycle, soxl_blind as blind
from research.range_mtf_journal import write_observation

T = 1_791_000_000_000
S = cycle.SOXL


def feed(tf, end, n, *, symbol):
    step = cycle.STEPS[tf]
    return [[str(t), '40.04','40.05','40','40.04',str(step//1000),'0','0','1']
            for t in reversed(range(end-step*n,end,step))]


def record(t=T,fetch=feed):
    obs, sec = cycle.collect(t,symbol=S,fetch=fetch)
    return dict(symbol=S,observation=obs,seconds=sec,asof_ms=t,generated_ms=t+2500)


class TestBlind(unittest.TestCase):
    def test_inputs_only(self):
        r=record()
        r['outcome_price'] = r['observation']['profit'] = r['observation']['inputs']['future'] = 'secret_future'
        html,n=blind.render([r],now_ms=T+5000)
        self.assertEqual(n,1)
        self.assertNotIn('secret_future',html)
        card=json.loads(re.search(r'const data=(.+), labels=',html).group(1))[0]
        self.assertEqual(set(card),{'id','symbol','asof_ms','generated_ms','side','quote','charts'})
        for tf,step in {'1m':60000,'15s':15000,'5m':300000,'15m':900000}.items():
            self.assertEqual(card['charts'][tf][-1][0]+step,T//step*step)
        self.assertIn('offline_blind_replay',html)
        self.assertIn('default-src \'none\'',html)
        self.assertNotIn('localStorage',html)

    def test_bad_inputs(self):
        for k in ('seconds','trend','five','quote','generated','expired','identity'):
            r=record()
            if k=='seconds':r['seconds'][-1][0]=T
            if k in ('trend','five'):r['observation']['inputs'][k][-1][0]=T
            if k=='quote':r['observation']['sides']['long']['quote']=9999.
            if k=='generated':r['generated_ms']=T-1
            if k=='expired':r['generated_ms']=T+blind.FIVE
            if k=='identity':r['symbol']='BTC-USDT-SWAP'
            with self.subTest(k=k), self.assertRaises(ValueError): blind.make_card(r)
        with self.assertRaises(ValueError): blind.cards([record()],now_ms=T)
        with self.assertRaises(ValueError): blind.cards([record(),record()],now_ms=T+9999)

    def test_fallback(self):
        def native(tf,*a,**kw):
            if tf=='1s':raise TimeoutError()
            return feed(tf,*a,**kw)
        r=record(fetch=native)
        self.assertNotIn('15s',blind.make_card(r)['charts'])
        self.assertEqual(r['observation']['soxl_trend']['status'],'partial')
        r['observation']['inputs']['native_1m_fallback'][-1][0]=T
        with self.assertRaises(ValueError):blind.make_card(r)

    def test_legacy(self):
        r=record()
        five=r['observation']['inputs'].pop('five')
        self.assertIsNone(blind.make_card(r))
        self.assertIsNotNone(blind.make_card(r,five[:-1]))

    def test_sizing_and_spacing(self):
        ts=[T-31*blind.DAY,T,T+blind.FIVE,T+blind.GAP,T+2*blind.GAP]
        result=blind.cards(map(record,ts),limit=2,now_ms=ts[-1]+5000)
        self.assertEqual([c['asof_ms'] for c in result],ts[-2:])
        self.assertEqual(blind.cards([record()],now_ms=T+31*blind.DAY),[])
        for limit in (0,61,True):
            with self.assertRaises(ValueError):blind.cards([],now_ms=T,limit=limit)

    def test_cli_ro(self):
        with TemporaryDirectory() as d:
            r=record()
            write_observation(d,r['observation'],r['seconds'],generated_ms=r['generated_ms'])
            f=Path(d)/S/'observations.sqlite3'
            old=f.read_bytes()
            path=Path(d)/'review.html'
            with patch.object(blind.time,'time_ns',return_value=(T+9000)*1_000_000):
                blind.main(['--journal',d,'--output',str(path)])
            self.assertIn('range_close_v1',path.read_text('utf8'))
            self.assertEqual(old,f.read_bytes())


class TestTrendAdapter(unittest.TestCase):
    def test_alignment_and_calls(self):
        for offset in (0,1,2):
            f=Mock(side_effect=feed)
            t=T//900_000*900_000+offset*blind.FIVE
            with patch('research.soxl_trend.detect',return_value={'research_only':True}) as detect:
                r=record(t, f)
            self.assertEqual(f.call_count,2)
            self.assertEqual(detect.call_count,2)
            self.assertEqual(r['observation']['soxl_trend']['1m'],{'research_only':True})
            for call in detect.call_args_list:
                five,fifteen,micro=call.args
                self.assertEqual(len(five),60+offset)
                self.assertEqual(len(fifteen),20)
                self.assertEqual(fifteen[-1][0]+900000,t//900000*900000)
                self.assertEqual(micro[-1][0]+call.kwargs['confirm_seconds']*1000,t)
                self.assertEqual(micro[-1][2],4005)

    def test_missing_older_history_preserves_range(self):
        r=record()
        def short(tf,end,n,**kw):return feed(tf,end,min(n,11) if tf=='5m' else n,**kw)
        s=record(fetch=short)
        self.assertEqual(s['observation']['soxl_trend']['status'],'unavailable')
        self.assertEqual(s['observation']['sides'],r['observation']['sides'])
        self.assertEqual(s['observation']['trend_status'],'ok')
        f=Mock(side_effect=feed)
        other,_=cycle.collect(T,symbol='NVDA-USDT-SWAP',fetch=f)
        self.assertNotIn('soxl_trend',other)
        self.assertLessEqual(f.call_args_list[0].args[2],11)
