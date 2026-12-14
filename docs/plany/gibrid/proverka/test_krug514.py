"""Synthetic-only K517 tests."""
import unittest
import numpy as np
import pandas as pd
import krug514 as c


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.days=pd.date_range('2014-01-01',periods=90)
        self.raw=pd.MultiIndex.from_product([c.TICKERS,self.days],names=['ticker','date']).to_frame(index=False).assign(rv=1.)
        self.query=pd.DataFrame(dict(ticker=c.TICKERS,date=self.days[55],h=1))

    def test_constant(self):
        q=c.features(self.raw,self.query)
        self.assertTrue(q.rho.eq(1).all() and q.S.eq(0).all())
        m=c.fit(c.pairs(self.raw),self.days[55])
        np.testing.assert_array_equal(c.predict(q,m)[0],1)

    def test_irregular_calendar(self):
        p=self.raw.loc[~(self.raw.date.eq(self.days[40])&self.raw.ticker.eq('PHOR'))]
        f=c.features(p,self.query.iloc[[0]])
        self.assertTrue(f.S.isna().all())
        self.assertEqual(f.B.iloc[0],1)

    def test_median_and_concentration(self):
        self.raw.loc[self.raw.date.between(self.days[40],self.days[54]),'rv']=10
        x=c.features(self.raw,self.query)
        self.assertTrue(x.S.eq(1).all())
        np.testing.assert_allclose(x.rho,157**2/(22*1507))

    def test_last_label_and_zero(self):
        p=c.pairs(self.raw)
        date=self.days[30]
        x=p.loc[p.date.eq(date)&p.h.eq(1)].copy()
        x.loc[x.index[3],'tp']=self.days[33]
        x.loc[x.index[1],'R']=0.
        self.assertFalse(c.fit(x,self.days[33])['G'])
        self.assertAlmostEqual(c.fit(x,self.days[34])['G'][1,0],(16+22*17)/23)
        self.assertFalse(c.fit(x.iloc[1:],self.days[34])['G'])

    def test_odd_split(self):
        p=c.pairs(self.raw)
        x=p.loc[p.h.eq(1)&p.ticker.eq('AFLT')&p.B.gt(0)].iloc[:3].copy()
        x['R']=[1.,3.,5.]
        m=c.fit(x,self.days[55])
        ctr=m['h_centers'][0,1]
        l,r=(1+22*ctr)/23,(8+22*ctr)/24
        self.assertAlmostEqual(m['b'][1,'AFLT'],ctr+(l/r)*(m['a'][1,'AFLT']-ctr))
        one=c.fit(x.iloc[:1],self.days[55])
        self.assertEqual(one['b'][1,'AFLT'],one['h_centers'][0,1])

    def test_truncate_and_replace(self):
        self.raw.rv=np.random.default_rng(42).lognormal(size=len(self.raw))
        day=self.days[55]
        cut=self.raw.loc[self.raw.date.lt(day)]
        alt=self.raw.copy()
        alt.loc[alt.date.ge(day),'rv']=1000
        def run(raw,q):
            return c.predict(c.features(raw,q),c.fit(c.pairs(raw),day))[0]
        allrows=run(self.raw,self.query)
        for raw in (cut,alt):
            np.testing.assert_allclose(run(raw,self.query.iloc[[0]]),allrows[[0]],rtol=1e-14)
            np.testing.assert_allclose(run(raw,self.query),allrows,rtol=1e-14)

    def test_fallback(self):
        self.raw.loc[self.raw.ticker.eq('PHOR')&self.raw.date.eq(self.days[40]),'rv']=0
        q=c.features(self.raw,self.query)
        self.assertTrue(q.S.isna().all())
        model=c.fit(c.pairs(self.raw),self.days[55])
        X,V=c.predict(q,model)
        np.testing.assert_allclose(X[:,2],V,equal_nan=True)
        self.assertTrue(np.isnan(X[c.TICKERS.index('PHOR')]).all())


if __name__=='__main__':
    unittest.main(verbosity=2)
