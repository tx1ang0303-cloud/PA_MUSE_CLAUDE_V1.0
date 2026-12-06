import unittest
from research.soxl_trend import detect, FIVE, QUARTER


class PullbackTest(unittest.TestCase):
    def setUp(self):
        self.t=100*QUARTER+FIVE
        def make(values,step,end):
            return [[end-(len(values)-i)*step,c,h,l,c,1] for i,(l,h,c) in enumerate(values)]
        self.f=make([(100,130,115),(98,117,103),(99,118,114)],FIVE,self.t)
        self.q=make([(80,130,90+i) for i in range(20)],QUARTER,self.t-FIVE)
        self.m=make([(106,112,110),(108,116,114)],60000,self.t)

    def get(self,period=60):
        return detect(self.f,self.q,self.m,asof_ms=self.t,confirm_seconds=period)

    def test_long(self):
        x=self.get()
        self.assertEqual((x['side'],x['stop_ticks'],x['target_ticks'],x['reference_ticks']),
                         ('long',97,130,114))
        self.assertTrue(x['research_only'])

    def test_short(self):
        for series in [self.f,self.q,self.m]:
            for b in series:
                b[1:5]=[220-b[k] for k in [1,3,2,4]]
        x=self.get()
        self.assertEqual((x['side'],x['stop_ticks'],x['target_ticks']),('short',123,90))

    def test_micro_15s(self):
        self.m[0][0]=self.t-30000
        self.m[1][0]=self.t-15000
        self.assertEqual(self.get(15)['confirm_seconds'],15)
        self.assertIsNone(self.get())

    def test_malformed_or_future(self):
        for attr in ['f','m','q']:
            rows=getattr(self,attr)
            for bad in (rows[:-1],None,rows[::-1],rows+[rows[-1]],
                        rows[:-1]+[[self.t]+rows[-1][1:]]):
                setattr(self,attr,bad)
                self.assertIsNone(self.get())
            setattr(self,attr,rows)
        self.t+=1
        self.assertIsNone(self.get())

    def test_no_signal_cases(self):
        for series,ix,key,bad in [
            (self.f,1,3,102), (self.f,1,4,100), (self.f,1,4,115),
            (self.f,2,3,97), (self.f,2,2,130),
            (self.m,0,2,114), (self.m,1,2,119), (self.m,1,4,115),
            (self.m,1,5,0), (self.m,1,5,'NaN'), (self.m,1,4,114.0),
        ]:
            old=series[ix][key]
            series[ix][key]=bad
            self.assertIsNone(self.get())
            series[ix][key]=old

    def test_flat_and_countertrend(self):
        for b in self.q:
            b[4]=95
        self.assertIsNone(self.get())
        self.q[-1][4]=90
        self.assertIsNone(self.get())


class ReplayTest(unittest.TestCase):
    def setUp(self):
        try:
            import numpy
        except ImportError:
            self.skipTest('optional numpy needed for offline replay')
        from research import soxl_trend_replay as r
        self.r=r
        self.x=numpy.zeros((2000,3),dtype=int)
        self.c=dict(t=5,side='long',stop_ticks=90,target_ticks=115)

    def test_invalid_before_submission(self):
        self.x[9]=115
        self.x[10]=110
        self.assertEqual(self.r.path(self.x,self.c,5)['state'],'invalid_before_entry')

    def test_ambiguous_stop_and_cost(self):
        self.x[10]=[99,104,100]
        self.x[11]=[88,116,104]
        v=self.r.path(self.x,self.c,5)
        self.assertEqual((v['entry'],v['exit'],v['reason'],v['free']),(104,88,'stop',12))
        v['et']='2026-10-10'
        self.assertEqual(self.r.stats([v])['bp']['10']['mean'],v['gross_bp']-10)

    def test_target_through(self):
        self.x[10]=100
        self.x[11]=115
        self.x[12]=117
        v=self.r.path(self.x,self.c,5)
        self.assertEqual((v['exit'],v['reason'],v['free']),(115,'target',13))

    def test_account_occupancy(self):
        self.x[10]=101
        trace=self.r.account(self.x,[self.c,dict(self.c,t=10),dict(self.c,t=15)],5)
        self.assertEqual([v['state'] for v in trace],['filled','busy','busy'])

    def test_entry_gap(self):
        self.x[10]=118
        self.x[12]=116
        v=self.r.path(self.x,self.c,5)
        self.assertEqual((v['entry'],v['exit'],v['reason']),(118,116,'entry_outside'))
