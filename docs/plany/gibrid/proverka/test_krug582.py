import unittest
from test_krug579 import Synthetic579
import krug582 as m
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


class PreOpen(unittest.TestCase):
 def setUp(self):
    self.axis=pd.date_range('2015-03-01',periods=35)
    self.s=self.axis[31]
    self.dates=self.axis[25:32]
    self.raw=pd.MultiIndex.from_product([self.axis,m.TICKERS],names=['date','ticker']).to_frame(index=False)
    self.raw['rv']=np.arange(len(self.raw),dtype=float)+1
    self.rng=np.random.default_rng(42)
    self.cube=np.exp(self.rng.normal(0,.01,(35,51,17)))
    self.model=fixture()[1]
 def calc(self,raw,cube,axis):
    states=m.old.stock_features(cube);personal={}
    for i,name in enumerate(m.TICKERS):
        keep=raw.loc[raw.ticker==name,'date']
        personal[name]=pd.DataFrame(states[:,:,0] if False else states[:,i,:],index=axis,columns=m.FIELDS).reindex(keep)
    return m.hypothetical(raw,personal,self.dates)
 def test_omit_replace(self):
    a=self.calc(self.raw,self.cube,self.axis)
    for t in list(m.TICKERS)+[None]:
        who=self.raw.ticker.eq(t) if t else self.raw.ticker.notna()
        mask=self.raw.date.ge(self.s)&who
        cut=self.raw[~mask].copy()
        mod=self.raw.copy();mod.loc[mask,'rv']=0
        if t:
            cube=self.cube.copy();cube[31:,:,list(m.TICKERS).index(t)]=np.nan
            b=self.calc(cut,cube,self.axis)
        else:b=self.calc(cut,self.cube[:31],self.axis[:31])
        alt=self.cube.copy();alt[31:]=1.
        c=self.calc(mod,alt,self.axis)
        for state in (b,c):
            pd.testing.assert_frame_equal(a,state,check_exact=True)
            for x,y in zip(m.groups(a,self.model,22)[1:],m.groups(state,self.model,22)[1:]):
                np.testing.assert_array_equal(x,y)
 def test_personal_missing(self):
    t=m.TICKERS[0];other=m.TICKERS[1]
    raw=self.raw.loc[~((self.raw.ticker==t)&self.raw.date.eq(self.axis[30]))].copy()
    a=self.calc(raw,self.cube,self.axis)
    last=a[a.date.eq(self.s)].set_index('ticker')
    self.assertEqual(last.at[t,'feature_source'],self.axis[29])
    self.assertEqual(last.at[other,'feature_source'],self.axis[30])
    self.assertEqual(last.at[t,'B'],raw[(raw.ticker==t)&(raw.date<self.s)].rv.iloc[-22:].mean())
    altered=raw.copy();altered.loc[(raw.ticker==t)&raw.date.eq(self.axis[9]),'rv']=0
    z=self.calc(altered,self.cube,self.axis)
    self.assertTrue(z[z.date.eq(self.s)&z.ticker.eq(t)].B.isna().all())
    cube=self.cube.copy();cube[29,:,0]=np.nan
    z=self.calc(raw,cube,self.axis)
    self.assertTrue(z[z.date.eq(self.s)&z.ticker.eq(t)].x5.isna().all())
    no=self.calc(raw[raw.ticker.ne(t)],self.cube,self.axis)
    self.assertTrue(no[no.ticker.eq(t)].B.isna().all())
    self.assertEqual(len(m.groups(no,self.model,22)[0]),0)
if __name__=='__main__':unittest.main(verbosity=2)
