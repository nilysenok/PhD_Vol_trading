"""K587, including inherited K586 tests before historical inputs."""
from test_krug583 import Synthetic
import unittest
import krug584 as m
import numpy as np
import pandas as pd
class Past(unittest.TestCase):
 def test_equal_constant(self):
    for h in m.H:
        y=np.ones(h+27);z=np.zeros_like(y)
        t,x,M,_=m.gap(y,z,h)
        self.assertEqual((t,x,M),(0,(0,0,0),(0.,0.,0.)))
        self.assertEqual(m.gap(y[:-1],z[:-1],h),None)
        y[:5]*=2
        if h>=5:self.assertEqual(m.gap(y,z,h)[2],(0.,0.,0.))
 def test_components(self):
    rng=np.random.default_rng(180)
    for h in m.H:
        y=rng.uniform(.0001,.02,27+h);z=y*rng.uniform(size=len(y))
        t,x,M,_=m.gap(y,z,h)
        ref=[]
        for j in range(1,6):
            w=y[j+h:]
            a=w[:5].mean();d=w[:22].mean()
            ref.append((m.loss(y[j-1],d)-m.loss(y[j-1],a)))
        self.assertAlmostEqual(sum(M),np.mean(ref),13)
        self.assertEqual((t,x),m.gap(y*4,z*4,h)[:2])
        self.assertEqual(m.gap(y,np.zeros_like(z),h)[2][2],0.)
        # Most distant eligible D_j observation participates only in D5.
        alt=y.copy();alt[-1]*=10
        self.assertNotEqual(m.gap(alt,z,h)[2],M)
        for i in range(len(y)):
            changed=y.copy();changed[i]=0
            self.assertIsNone(m.gap(changed,z,h))
 def test_covariance(self):
    y=np.arange(1.,50);z=np.zeros_like(y)
    z[:5]=np.arange(5)/5
    a=m.gap(y,z,22);z[:5]=z[4::-1]
    b=m.gap(y,z,22)
    self.assertEqual(a[0],b[0]);self.assertEqual(a[2][0],b[2][0])
    self.assertAlmostEqual(sum(a[2]),sum(b[2]),14)
    self.assertTrue(a[2][-1]*b[2][-1]<0)
 def test_timing(self):
    rng=np.random.default_rng(55)
    data=pd.DataFrame(dict(ticker='TEST',date=pd.bdate_range('2015-01-01',periods=60),rv=rng.random(60)+1,jump=rng.random(60)))
    for h in m.H:
        s=data.date.iloc[55]
        vals=[]
        mutated=data.copy();mutated.loc[mutated.date>=s,'rv']=1e7
        for tape in (data,data.iloc[:55],mutated):
            table=m.sequence(tape,h)[0]
            q=pd.DataFrame(dict(ticker=['TEST'],date=[s],h=[h]))
            vals.append(m.append({('TEST',h):table},q))
        for v in vals[1:]:pd.testing.assert_frame_equal(vals[0],v,check_exact=True)
        self.assertEqual(vals[0].feature_source.iloc[0],data.date.iloc[54])
 def test_legacy_rows(self):
    q=pd.DataFrame(dict(ticker=['TEST'],date=[pd.Timestamp('2016-01-01')],h=[0]))
    r=m.append({},q)
    self.assertTrue(r[list(m.FIELDS)].isna().all().all())
    pd.testing.assert_frame_equal(r[q.columns],q)
 def test_timer(self):
    self.assertAlmostEqual(.05*m.loss(1.2,1.),.000884,6)
    self.assertAlmostEqual(.05*m.loss(1.,1.2),.000783,6)
if __name__=='__main__':unittest.main(verbosity=2)
