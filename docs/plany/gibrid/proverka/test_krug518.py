import unittest
import numpy as np
import pandas as pd
import krug518 as c


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.days=pd.date_range('2014-01-01',periods=122)
        self.raw=pd.MultiIndex.from_product([c.TICKERS,self.days],names=['ticker','date']).to_frame(index=False)
        self.raw['rv']=np.random.default_rng(42).lognormal(size=len(self.raw))
        self.q=pd.DataFrame(dict(ticker=c.TICKERS,date=self.days[110],h=5))

    def test_graph(self):
        m=c.design(self.raw)
        w=c.weights(m,self.days[100],0,False)
        self.assertEqual(w[0],0)
        self.assertAlmostEqual(np.abs(w).sum(),1)
        x=m[0].loc[m[0].index<self.days[100]].dropna().to_numpy()
        v=np.corrcoef(x.T)[0]
        v[0]=0
        np.testing.assert_allclose(w,v/np.abs(v).sum(),atol=1e-14)
        med=c.market(m,self.days[100])['AFLT'][5].iloc[-1]
        self.assertAlmostEqual(med,np.median(m[0].iloc[-1,1:]))

    def test_lag(self):
        raw=self.raw.loc[~(self.raw.date.eq(self.days[64])&self.raw.ticker.eq('AFLT'))]
        m=c.design(raw)
        self.assertEqual(m[2].iloc[63,0],self.days[65])
        self.assertEqual(m[1].iloc[63,0],m[0].iloc[65,0])
        self.assertIsNone(c.weights(m,self.days[43],0,True))
        self.assertIsNotNone(c.weights(m,self.days[44],0,True))
        x=m[0].iloc[21:65].dropna()
        partial=c.weights(m,self.days[65],0,True)
        x=x.loc[m[2].loc[x.index,'AFLT']<self.days[65]]
        A=np.column_stack([np.ones(len(x)),x.AFLT])
        Y=np.column_stack([x.to_numpy(),m[1].loc[x.index,'AFLT']])
        z=Y-A@np.linalg.lstsq(A,Y,rcond=None)[0]
        v=np.corrcoef(z.T)[-1,:17]
        v[0]=0
        np.testing.assert_allclose(v/np.abs(v).sum(),partial,atol=1e-13)

    def test_constant(self):
        self.raw.rv=1.
        m=c.design(self.raw)
        for lead in (False,True):
            self.assertIsNone(c.weights(m,self.days[100],0,lead))

    def test_curvature(self):
        rng=np.random.default_rng(77)
        x,y,r=rng.normal(size=35),rng.normal(size=35),rng.uniform(size=35)
        a,b=c.regress(x,y,r)
        z=y-a-b*x
        self.assertAlmostEqual(np.dot(z,r),0)
        self.assertAlmostEqual(np.dot(z*x,r),0)
        g=c.gamma(z,r)
        self.assertAlmostEqual(22*g+np.sum(z*(1-r*np.exp(-g*z))),0)
        self.assertEqual(c.gamma(z[:21],r[:21]),0)
        self.assertEqual(c.gamma(z,np.zeros_like(r)),0)
        self.assertEqual(c.gamma(np.ones(40),np.full(40,20.)) ,1)
        self.assertEqual(c.gamma(-np.ones(40),np.full(40,20.)) ,-1)

    def test_gap(self):
        raw=self.raw.loc[~(self.raw.date.eq(self.days[109])&self.raw.ticker.eq('PHOR'))]
        m=c.design(raw)
        q=c.queries(raw,self.q,m)
        self.assertEqual(q.d.iloc[0],self.days[109])
        self.assertEqual(q.d.iloc[c.TICKERS.index('PHOR')],self.days[108])
        X,V,ok,_=c.predict(q,c.fit(c.pairs(raw),self.days[90]))
        np.testing.assert_array_equal(X[0],V[0])
        self.assertFalse(ok[0].any())

    def test_truncate_and_replace(self):
        split=self.days[90]
        raw=self.raw
        alt=raw.copy()
        alt.loc[alt.date.ge(self.days[110]),'rv']=1e8
        cut=raw[raw.date.lt(self.days[110])]
        def run(p):
            history=c.pairs(p)
            q=c.queries(p,self.q,history[1])
            return c.predict(q,c.fit(history,split))[0]
        expected=run(raw)
        for p in (cut,alt):
            np.testing.assert_allclose(expected,run(p),atol=1e-14,rtol=1e-12)


if __name__=='__main__':
    unittest.main(verbosity=2)
