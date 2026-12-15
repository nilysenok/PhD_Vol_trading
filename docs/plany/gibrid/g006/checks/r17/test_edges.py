"""Extra exact-rank and pure source-calendar checks; no historical calls."""
import unittest
from fractions import Fraction as Q
from dataclasses import replace
import numpy as np
from model import fit,issue
from source import current_ready
from timeline import training,NAMES
from test_model import history,query

class EdgeTests(unittest.TestCase):
    def test_projection_rank_zero(self):
        rows=history()
        for i,r in enumerate(rows):r.update(B=1.,XP=1.,T=1.+i%3/4)
        f=fit(rows);self.assertEqual(f.projection_rank,0)
        self.assertEqual(f.gamma,(Q(0),Q(0)))
    def test_projection_rank_one(self):
        rows=history()
        for i,r in enumerate(rows):r.update(B=1.,XP=2.**(i%3),T=2.**(i%4))
        f=fit(rows);self.assertEqual(f.projection_rank,1)
        self.assertEqual(f.gamma[0],0)
    def test_exact_linear_b(self):
        rows=history()
        for i,r in enumerate(rows):
            x=2.**(i%3);r.update(B=1.,XP=x,T=x*x)
        f=fit(rows);self.assertEqual(f.gamma,(Q(0),Q(1)))
        a=issue(f,query(B=1,XP=4,T=16));self.assertEqual(a['eta'],0)
        self.assertEqual(a['z'][1],a['z'][2])
    def test_positive_constant_b(self):
        rows=history()
        for r in rows:r['T']=2*r['XP']
        f=fit(rows);self.assertEqual(f.varb,0)
        a=issue(f,query());self.assertEqual(len(set(a['mu'])),1)
    def test_current_b_only_changes_one(self):
        f=fit(history());a=issue(f,query());b=issue(f,query(T=6))
        self.assertEqual(a['z'][0],b['z'][0]);self.assertEqual(a['z'][2],b['z'][2])
        self.assertEqual(a['bhat'],b['bhat'])
    def test_rounding_midpoint(self):
        f=fit(history());v=Q(1)+Q(1,2**53)
        f=replace(f,yc=v,beta0=(Q(0),)*2,beta1=(Q(0),)*3)
        self.assertEqual(issue(f,query())['mu'],[1.]*3)
    def test_break_not_compressed(self):
        from timeline import target
        ds=['2015-01-19','2015-01-20','2015-01-21'];ys=[1.,float('nan'),2.]
        self.assertEqual(target(ds,ys,ds[0],2),('2015-01-21',2.))
    def test_zero_kept_in_training(self):
        rows=history();rows[0]['Y']=0
        self.assertIn(rows[0],training(rows,'2015-04-01','AFLT','E2016'))
    def axes(self):
        d=np.array(['2015-01-01','2015-01-03','2015-01-07'],dtype='datetime64[D]')
        return [(d.copy(),np.ones(3))for _ in range(17)]
    def test_current_day_never_seen(self):
        axes=self.axes();self.assertTrue(current_ready(axes,'2015-01-07','2015-01-01',True))
        for _,y in axes:y[-1]=0
        self.assertTrue(current_ready(axes,'2015-01-07','2015-01-01',True))
    def test_common_previous(self):
        axes=self.axes();axes[-1]=(axes[-1][0][[0,2]],np.ones(2))
        self.assertFalse(current_ready(axes,'2015-01-07','2015-01-01',True))
    def test_common_block_start(self):
        self.assertFalse(current_ready(self.axes(),'2015-01-03','2015-01-03',True))
        self.assertTrue(current_ready(self.axes(),'2015-01-04','2015-01-03',True))
    def test_missing_params_not_T_equals_XP(self):
        self.assertFalse(current_ready(self.axes(),'2015-01-07','2015-01-01',False))
    def test_zero_previous_and_IRAO_nan(self):
        for bad in (0.,float('nan')):
            axes=self.axes();axes[3][1][1]=bad
            self.assertFalse(current_ready(axes,'2015-01-07','2015-01-01',True))
    def test_cut_forecasts_not_future(self):
        axes=self.axes();trim=[(d[d<np.datetime64('2015-01-07')],y[d<np.datetime64('2015-01-07')])for d,y in axes]
        self.assertEqual(current_ready(axes,'2015-01-07','2015-01-01',True),current_ready(trim,'2015-01-07','2015-01-01',True))

if __name__=='__main__':unittest.main()
