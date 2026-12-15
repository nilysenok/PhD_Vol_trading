import unittest
from test_krug579 import Synthetic579
import krug580 as m
import pandas as pd
import numpy as np

def fixture():
    rng=np.random.default_rng(42)
    ds=pd.date_range('2015-03-01',periods=3)
    cal=pd.MultiIndex.from_product([ds,m.TICKERS],names=['date','ticker']).to_frame(index=False)
    cal['feature_source']=cal.date-pd.to_timedelta(1+np.arange(len(cal))%2,unit='D')
    cal['B']=rng.uniform(.1,2,len(cal));cal['N1']=3;cal['N2']=3
    for field in m.FIELDS[:3]:cal[field]=rng.integers(0,2,len(cal))
    for field in m.FIELDS[3:6]:cal[field]=1
    jobs={}
    for i,name in enumerate(m.TICKERS):
        co={}
        for k in m.K:
            co[k,'P']=dict(values=rng.uniform(.5,1.4,4))
            co[k,'T']=dict(values=np.array([.8,.8,1.1,1.1]))
        jobs[22,name]=dict(co=co,eligible=22,n=22,c=1.,level=1.25)
    return cal,(None,jobs,None)

class TestComposition(unittest.TestCase):
    def test_constant_neutral_permutation(self):
        u=np.arange(1.,18)[None,:]
        p=m.compose(u,2*u)
        for k,v in enumerate([2*u,u,2*u]):np.testing.assert_array_equal(p[:,:,k],v)
        g=u[:,::-1];p=m.compose(u,g)
        np.testing.assert_array_equal(p[:,:,0],u);np.testing.assert_array_equal(p[:,:,1],g)
        np.testing.assert_allclose(m.compose(g,u),p[:,::-1,:])
    def test_extreme(self):
        u=np.ones((1,17));g=u*2;g[0,0]=1e36;u[0,0]=1e37
        p=m.compose(u,g)
        self.assertEqual(p[0,0,2],2e37)
        g[0,0]=1e33
        self.assertEqual(m.compose(u,g)[0,0,2],2e37)
    def test_group_source(self):
        c,model=fixture();q=c.iloc[:17].assign(h=22,rv=1.)
        run=lambda cal,rows:m.apply(rows,cal,model,np.ones(len(rows)))
        P,T,V,ok=run(c,q)
        self.assertTrue(ok.all())
        for test in (q.assign(rv=0),q.iloc[:-1],q.iloc[:1]):
            for ref,v in zip((P,T,V,ok),run(c,test)):np.testing.assert_array_equal(ref[:len(v)],v)
        for cal in (c.drop(index=0),c.assign(B=c.B.mask(c.index==0)),c.assign(N2=c.N2.mask(c.index==0,1))):
            a=run(cal,q);self.assertFalse(a[-1].any());np.testing.assert_array_equal(a[0],1.)
        for cal in (c.iloc[:17],c.assign(B=c.B.mask(c.index>=17,1e30)),c.iloc[::-1]):
            np.testing.assert_array_equal(P,run(cal,q)[0])
        self.assertLess(m.identity(q,P,T,V,ok)['identity_max'],1.e-12)
        for job in model[1].values():job['eligible']=21
        self.assertFalse(run(c,q)[-1].any())
    def test_scenario(self):
        self.assertAlmostEqual(.1*m.loss(1.1,1),.000469,6)
        self.assertAlmostEqual(.1*m.loss(1.,1.1),.000440,6)
        self.assertAlmostEqual((1/1.1-1)*(1/.9-1),-.010101,6)

if __name__=='__main__':unittest.main(verbosity=2)
