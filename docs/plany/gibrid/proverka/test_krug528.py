import unittest
import krug528 as m
from krug528 import np,pd


def sample(days=70):
    d=pd.date_range('2014-06-01',periods=days)
    z=pd.MultiIndex.from_product([d,m.TICKERS],names=['date','ticker']).to_frame(index=False)
    z['rv']=np.exp(np.random.default_rng(42).standard_normal(len(z)))
    z['B']=1.
    z['tp']=z.date
    return z


class Tests(unittest.TestCase):
    def test_penalty(self):
        z=sample()
        z.loc[z.index%7==0,'rv']=0
        z=z.drop(index=[1,2,11,101])
        scores=[]
        m.scale(z,scores)
        self.assertEqual(len(scores),65)
        self.assertTrue((np.diff(scores)<=1e-10).all())
        self.assertGreater(scores[0],scores[-1])

    def test_empty(self):
        z=sample()
        f,n=m.scale(z.iloc[:0])
        np.testing.assert_array_equal(f,1.)
        np.testing.assert_array_equal(n,0)
        f,n=m.scale(z[z.ticker==m.TICKERS[1]])
        np.testing.assert_allclose(f[0],f[1,0])
        self.assertEqual(f[1,-1],f[1,1])

    def test_common(self):
        z=sample()
        z['rv']=np.repeat(np.arange(70.),17)
        f,n=m.scale(z)
        np.testing.assert_allclose(f[:,2],f[:,0])
        np.testing.assert_allclose(f[:,4],(sum(range(70))+17*f[:,1])/87,rtol=1e-14)
        q=z[z.rv>0]
        self.assertAlmostEqual(m.decomposition(q,q.B)['personal'],0)

    def test_cut(self):
        raw=sample()
        cut=pd.Timestamp('2014-07-26')
        raw.loc[1,'rv']=0.
        raw=raw.drop(index=[23,51,287])[['ticker','date','rv']]
        def run(x):
            p=m.control.pairs(x)
            model=m.fit(p,cut)
            for h in m.H:
                use=p.tp.lt(cut)&p.h.eq(h)&p.B.gt(0)
                self.assertEqual(model[h][1].sum(),int(use.sum()))
            q=m.control.features(x,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1)))
            return np.column_stack([q.B,m.predict(q,model)[0]])
        expected=run(raw)
        np.testing.assert_array_equal(expected,run(raw[raw.date<cut]))
        raw.loc[raw.date>=cut,'rv']=999
        np.testing.assert_array_equal(expected,run(raw))

    def test_unbalanced(self):
        z=sample().drop(index=[4,5,6,9,21,80])
        d=m.decomposition(z,z.B)
        self.assertAlmostEqual(d['market']+d['personal'],d['total'])
        self.assertAlmostEqual(d['total'],z.assign(l=m.loss(z.rv,z.B)).groupby('ticker').l.mean().mean())
        self.assertGreater(d['personal'],0)

    def test_shares(self):
        z=sample(3)
        z.rv=1.
        z.loc[z.date==z.date.min(),'rv']=0.
        z.loc[17,'rv']=18.
        z=z.drop(index=[34])
        f,n=m.scale(z)
        self.assertAlmostEqual(f[0,2]/f[0,0],(9+17)/18)
        self.assertAlmostEqual(f[1,2]/f[1,0],(.5+17)/18)


if __name__=='__main__':unittest.main(verbosity=2)
