import unittest
from dataclasses import replace
from retest77_line import BreakTest,check,strategy
from test_follow73 import P,feed
from test_retain76 import setup
from trend70_data import START

def make(kind="double",d=1,**opts):
    p=replace(P,side=d,level=100-.2*d,stop=100-2*d)
    return BreakTest(p,strategy(kind,fee=14,**opts),.01,(100,1.,1.,100.))

def inside(h,k,c=99.6):
    feed(h,k,100,100.15,99.4,c)

class LineTests(unittest.TestCase):
    def test_hash(self):check()
    def test_ignore_entry(self):
        h=make("single")
        inside(h,0)
        self.assertEqual(h.once,0)
        inside(h,1)
        self.assertEqual(h.defend,START+1800)

    def test_rollback_resets(self):
        for d in (-1,1):
            h=make(d=d)
            feed(h,0)
            inside(h,1)
            inside(h,2,99.8)
            inside(h,3)
            self.assertFalse(h.defend)
            inside(h,4)
            self.assertEqual(h.defend,START+4500)

    def test_once_only_and_slippage(self):
        for d in (-1,1):
            h=make(d=d,slip=5)
            feed(h,0)
            inside(h,1)
            inside(h,2)
            self.assertTrue(h.cut)
            self.assertFalse(h.executed)
            feed(h,3,99.6,99.9,99,99.3)
            self.assertEqual(h.executed,START+3600)
            self.assertAlmostEqual(h.partial,(100-.4*d)*(1-.0005*d))
            self.assertFalse(h.wanted_at)
            self.assertEqual(h.stop,h.p.stop)
            inside(h,4)
            inside(h,5)
            self.assertFalse(h.cut)
            self.assertEqual(h.q,.5)
            feed(h,6,100,104.5,99.6,104.1)
            self.assertEqual(h.tag,"recovery")

    def test_gap_before_defense(self):
        h=make()
        feed(h,0)
        inside(h,1)
        inside(h,2)
        feed(h,3,97.,99.,96.,98.)
        self.assertEqual(h.tag,"gap_stop")
        self.assertFalse(h.executed)

    def test_breaks_missing(self):
        h=make()
        feed(h,0)
        inside(h,1)
        h.step(START+1800,None,0)
        inside(h,3)
        self.assertFalse(h.defend)
        feed(h,4,volume=0)
        inside(h,5)
        self.assertFalse(h.defend)
        inside(h,6)
        self.assertTrue(h.defend)

    def test_original_cut_wins(self):
        h=make()
        for i in range(14):feed(h,i)
        inside(h,14)
        feed(h,15,99.6,99.8,98.7,98.8)
        self.assertTrue(h.cut)
        self.assertFalse(h.defend)
        inside(h,16)
        self.assertEqual(h.trim,"defense")

    def test_positive_and_negative_are_exclusive(self):
        h=make("combined")
        setup(h)
        feed(h,3,100.8,100.9,100.35,100.48)
        self.assertTrue(h.request)
        feed(h,4,100.55,100.8,100.4,100.6)
        self.assertTrue(h.bank)
        self.assertFalse(h.executed)
        self.assertEqual(h.trim,"harvest")
