import unittest
import numpy as np
import pandas as pd
import krug519 as c


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.days=pd.date_range('2014-01-01',periods=60)
        self.times=(self.days.to_numpy()[:,None]+c.TICKS.to_numpy()).ravel()
        self.frame=pd.DataFrame(dict(timestamp=self.times,close=1.,volume=1.))

    def test_exact_grid_and_gaps(self):
        f=self.frame.copy()
        f.loc[0,'timestamp']+=pd.Timedelta(seconds=1)
        f.loc[51,'volume']=-1
        f.loc[102,'close']=0
        f.loc[153:203,'volume']=0
        v,stats=c.profile(f,self.days)
        self.assertEqual(stats['complete'],56)
        self.assertTrue(np.isnan(v[:26]).all())
        np.testing.assert_allclose(v[26:],0,atol=1e-26)
        with self.assertRaises(AssertionError):
            c.profile(pd.concat((f,f.iloc[:1])),self.days)

    def test_profile(self):
        f=self.frame.copy()
        f.loc[22*51:23*51-1,'volume']=0
        f.loc[22*51,'volume']=1
        v,_=c.profile(f,self.days)
        self.assertAlmostEqual(v[22],1-1/51)
        self.assertAlmostEqual(v[23],(1-1/51)/22**2)
        f.close*=100
        f.volume*=50
        extra=f.iloc[:1].assign(timestamp=self.days[2],volume=1e9)
        actual,_=c.profile(pd.concat((f,extra)),self.days)
        np.testing.assert_allclose(actual,v,equal_nan=True,atol=1e-28)

    def test_cosh(self):
        np.testing.assert_array_equal(c.logcosh(np.zeros(4)),0)
        np.testing.assert_allclose(c.logcosh(np.array([1e4,-1e4])),1e4-np.log(2.))
        x=np.linspace(-10,10,101)
        np.testing.assert_allclose(c.logcosh(x),np.log(np.cosh(x)),atol=1e-14)

    def test_missing_cosh(self):
        z=np.array([np.nan,1.,-1.,100.,-100.,0.])
        with np.errstate(invalid="ignore"):
            before=np.logaddexp(z,-z)-np.log(2.)
        with np.errstate(invalid="raise"):
            np.testing.assert_array_equal(c.logcosh(z),before)
            q=pd.DataFrame(dict(ticker="AFLT",h=1,x=[np.nan],B=[np.nan],direction=[1.],H=[.1]))
            params={("AFLT",1):(np.ones(4),np.ones(4))}
            model=({"parameters":params},{("AFLT",1):.2},{("AFLT",1,k):(0.,0.,1.,100) for k in c.K})
            v,V,available,changed=c.predict(q,model)
            self.assertTrue(np.isnan(v).all() and np.isnan(V).all())
            self.assertFalse(available.any() or changed.any())
            base=pd.DataFrame(dict(w=[.25],f_harj=[1.],L=[1.],C=[1.],M=[1.],D=[0.],H152_P22=[2.]))
            for j in range(3):
                F,B,b=c.mixture(base,np.ones((1,3)),available[:,j],j)
                np.testing.assert_array_equal(F,base.H152_P22)
                np.testing.assert_array_equal(b,0.)

    def test_uncertainty(self):
        d=pd.date_range('2014-01-01',periods=400)
        p=pd.DataFrame(dict(tp=d,rv=np.exp(np.arange(len(d))%7),X=np.arange(len(d))%7))
        self.assertAlmostEqual(c.uncertainty(p,1.),0.)
        self.assertTrue(np.isnan(c.uncertainty(p.iloc[:100],1.)))
        p['X']=0.
        self.assertTrue(np.isnan(c.uncertainty(p,1.)))

    def test_sparse_calendar(self):
        f=pd.DataFrame(dict(ticker='AFLT',date=self.days,rv=1.)).drop(index=49)
        f.loc[48,'rv']=2.
        f.loc[50,'rv']=.5
        sig=f[['ticker','date']].assign(H=f.index)
        q=c.queries(f,f.loc[[50,51],['ticker','date']],sig)
        np.testing.assert_array_equal(q.H,[48,50])
        np.testing.assert_array_equal(q.direction,[1,-1])

    def test_profile_future(self):
        f=self.frame.copy()
        f.volume=np.random.default_rng(42).uniform(size=len(f))
        v,_=c.profile(f,self.days)
        d=self.days[42]
        changed=f.copy()
        changed.loc[changed.timestamp.ge(d),'volume']=0
        for obs in (changed,f.loc[f.timestamp.lt(d)]):
            now,_=c.profile(obs,self.days)
            np.testing.assert_allclose(now[:42],v[:42],rtol=0,atol=0,equal_nan=True)

    def test_truncate_and_replace(self):
        days=pd.date_range('2014-01-01',periods=395)
        raw=pd.MultiIndex.from_product([c.TICKERS,days],names=['ticker','date']).to_frame(index=False)
        rng=np.random.default_rng(42)
        raw['rv']=rng.lognormal(size=len(raw))
        profiles=raw[['ticker','date']].assign(H=rng.uniform(size=len(raw)))
        q=pd.DataFrame(dict(ticker=c.TICKERS,date=days[380],h=5))
        def run(p,f):
            model=c.fit(c.pairs(p,f),days[340])
            return c.predict(c.queries(p,q,f),model)[0]
        expected=run(raw,profiles)
        alt=raw.copy()
        alt.loc[alt.date.ge(days[380]),'rv']=1e8
        changed=profiles.copy()
        changed.loc[changed.date.ge(days[380]),'H']=np.nan
        for p,f in ((alt,changed),(raw[raw.date.lt(days[380])],profiles[profiles.date.lt(days[380])])):
            np.testing.assert_allclose(expected,run(p,f),atol=1e-14,rtol=1e-12)

    def test_boundary_and_zero(self):
        days=pd.date_range('2014-01-01',periods=120)
        raw=pd.MultiIndex.from_product([c.TICKERS,days],names=['ticker','date']).to_frame(index=False)
        raw['rv']=np.random.default_rng(45).lognormal(size=len(raw))
        p=c.pairs(raw,raw[['ticker','date']].assign(H=.25))
        p.loc[p.tp.eq(days[99]),'rv']=0
        personal,scales,coeff=c.fit(p,days[100])
        self.assertEqual(personal['max_tp'],days[99])
        self.assertEqual(personal['zeros'],17*4)
        self.assertEqual(coeff['AFLT',1,5][-1],0)
        self.assertEqual(coeff['AFLT',1,22][-1],77)
        self.assertTrue(np.isnan(scales['AFLT',1]))


if __name__=='__main__':
    unittest.main(verbosity=2)
