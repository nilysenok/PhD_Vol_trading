import unittest
import numpy as np
import pandas as pd
import krug521 as c


class Synthetic(unittest.TestCase):
    def setUp(self):
        dates=pd.date_range('2014-01-01',periods=395)
        self.days=dates
        self.raw=pd.MultiIndex.from_product([c.TICKERS,dates],names=['ticker','date']).to_frame(index=False)
        self.raw['rv']=np.random.default_rng(42).lognormal(size=len(self.raw))

    def test_project(self):
        B=np.array([1.,2.,4.,.25,1.])
        D=np.array([[4.,3.9,.05],[6.,2.,1.],[2.,4.,3.],[4.,2.,0.],[2.,2.,2.]])
        F=B[:,None]*(1+D)
        out,mask=c.project(F,B)
        np.testing.assert_array_equal(mask,[1,1,0,0,1])
        np.testing.assert_array_equal(out[1:],F[1:])
        a=np.array([-17.,21.,-4.])
        d=np.log(D[0])
        exp=d-a*(a@d)/(a@a)
        obs=np.log(out[0]-1)
        np.testing.assert_allclose(obs,exp,atol=1e-14)
        self.assertAlmostEqual(a@obs,0.,places=12)
        self.assertTrue((np.diff(obs)<=0).all())

    def test_extreme(self):
        F=np.array([[1e120,1e115,1.01],[1e100,1e110,1e120]])
        out,mask=c.project(F,np.array([1.,1.]))
        self.assertTrue(np.isfinite(out).all())
        np.testing.assert_array_equal(mask,[1,0])
        np.testing.assert_array_equal(out[1],F[1])

    def test_sign_threshold_and_discrete_quantile(self):
        p=c.control.pairs(self.raw)
        q=p[(p.ticker=='AFLT')&(p.h==1)&p.B.gt(0)].iloc[:24].copy()
        q['rv']=np.arange(len(q))/10
        q['B']=1.
        q['x']=0.
        q.loc[q.index[-1],'x']=1e-16
        q.loc[q.index[-2],'x']=-1e-16
        _,upper,bands=c.fit(q,self.days[60])
        self.assertFalse(upper)
        self.assertEqual(bands,{('AFLT',1,0):(.5,1.6)})
        _,_,bands=c.fit(q,q.tp.iloc[21])
        self.assertFalse(bands)

    def test_maximum_and_maturity(self):
        p=c.control.pairs(self.raw)
        q=p[(p.h==1)&p.B.gt(0)&p.ticker.isin(['AFLT','MTLR'])].copy()
        q=q[q.tp.isin([self.days[40],self.days[120],self.days[212]])]
        q['B']=1.
        q['x']=0.
        q['rv']=np.where(q.ticker.eq('MTLR'),3.,1.)
        q.loc[q.tp.eq(self.days[212]),'rv']=1e10
        _,upper,_=c.fit(q,self.days[212])
        self.assertAlmostEqual(upper['AFLT',1,0],(1+22*(4+22)/24)/23)
        self.assertFalse(c.fit(q,self.days[120])[1])

    def test_minimax(self):
        q=pd.DataFrame(dict(ticker=['AFLT']*3,h=[1,5,22],B=1.,x=0.))
        personal={'parameters':{('AFLT',h):(np.zeros(4),np.repeat(a,4)) for h,a in zip(c.H,[.4,.8,1.2])}}
        for r in (.25,.65,1.1):
            upper={('AFLT',h,0):r for h in c.H}
            x,V,*_=c.predict(q,(personal,upper,{}))
            for base,val in zip(V,x[:,0]):
                if base<1:
                    candidates=np.linspace(base,1.,301)
                    self.assertLessEqual(r*(1/val-1)+np.log(val),np.min(r*(1/candidates-1)+np.log(candidates))+1e-14)
                else:
                    self.assertEqual(val,base)

    def test_single_horizon_and_calendar(self):
        raw=self.raw.loc[~(self.raw.ticker.eq('AFLT')&self.raw.date.eq(self.days[338]))]
        query=pd.DataFrame(dict(ticker='AFLT',date=self.days[339],h=c.H))
        model=c.fit(c.control.pairs(raw),self.days[330])
        q=c.control.features(raw,query)
        self.assertAlmostEqual(q.X.iloc[0],np.log(raw.rv.iloc[337]))
        allrows=c.predict(q,model)[0]
        np.testing.assert_array_equal(allrows[[1]],c.predict(q.iloc[[1]],model)[0])

    def test_truncate_and_replace(self):
        split=self.days[340]
        t=self.days[380]
        q=pd.DataFrame(dict(ticker=c.TICKERS,date=t,h=5))
        def run(raw):
            return c.predict(c.control.features(raw,q),c.fit(c.control.pairs(raw),split))[0]
        expected=run(self.raw)
        changed=self.raw.copy()
        changed.loc[changed.date.ge(t),'rv']=1e12
        for frame in (changed,self.raw.loc[self.raw.date.lt(t)]):
            np.testing.assert_allclose(expected,run(frame),atol=1e-14,rtol=1e-12)

    def test_cold_start(self):
        q=c.control.features(self.raw,pd.DataFrame(dict(ticker=c.TICKERS,date=self.days[28],h=1)))
        x,V,mask,*_=c.predict(q,c.fit(c.control.pairs(self.raw),self.days[5]))
        self.assertFalse(mask.any())
        for j in range(3):
            np.testing.assert_array_equal(x[:,j],V)


if __name__=='__main__':
    unittest.main(verbosity=2)
