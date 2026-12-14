import unittest
from itertools import product
from scipy.integrate import quad
import krug525 as m
from krug525 import np,pd


def sample():
    dates=pd.date_range('2014-06-01',periods=115)
    raw=pd.MultiIndex.from_product([m.TICKERS,dates],names=['ticker','date']).to_frame(index=False)
    raw['rv']=np.exp(np.random.default_rng(625).normal(size=len(raw)))
    return raw


def run(x,t):
    z=m.inputs(x)
    q=m.queries(x,pd.DataFrame(dict(ticker='AFLT',date=t,h=[1,5,22])),z)
    return m.predict(q,m.fit(m.pairs(x,z),t))


class Tests(unittest.TestCase):
    def test_lr(self):
        u=np.linspace(-.9,1.3,11)
        w,a=m.filter_means(u[None,:])
        for j in range(11):
            for impulse in [True,False]:
                v=np.eye(11)[j] if impulse else (np.arange(11)>=j).astype(float)
                def kernel(x):
                    return np.exp((2*x*v@u-(1+v@v)*x*x)/2)/np.sqrt(2*np.pi)
                mass=quad(kernel,-np.inf,np.inf)[0]
                idx=j+1+11*impulse
                self.assertAlmostEqual(w[0,idx]/w[0,0],mass/11,places=11)
                if not impulse:
                    self.assertAlmostEqual(a[0,j]/w[0,idx],quad(lambda x:x*kernel(x),-np.inf,np.inf)[0]/mass,places=11)

    def test_runs(self):
        cases=np.array(list(product([-1,1],repeat=11)))
        z=m.runs(cases)
        for k in range(12):
            self.assertAlmostEqual(z[(cases>0).sum(axis=1)==k].mean(),0.)
        x=np.array([[1]*6+[-1]*5,[1,-1]*5+[1]])
        self.assertGreater(m.runs(x)[0],0)
        self.assertLess(m.runs(x)[1],0)

    def test_constant(self):
        z=m.standardize(np.full((3,22),.0131))
        np.testing.assert_array_equal(z,0.)
        np.testing.assert_array_equal(m.runs(z),0.)
        u=np.full((2,11),3.)
        u[1,:-1]=0.
        w,a=m.filter_means(u)
        self.assertGreater(a[0].sum(),a[1].sum())
        np.testing.assert_allclose(m.filter_means(-u)[1],-a)

    def test_foreign(self):
        x=sample()
        end=x.date.max()
        key=('AFLT',end)
        y=m.inputs(x).loc[key]
        u=lambda b:m.standardize(b.groupby('ticker').tail(22).rv.to_numpy().reshape(-1,22))
        w,a=m.filter_means(u(x.sort_values(['ticker','date'])))
        q=w[1:,1:12].mean(axis=0)
        self.assertAlmostEqual(y.shared,a[0]@(q-q.mean()))
        other=x.ticker.eq('MTLR')
        z=x[~(other&x.date.eq(end-pd.Timedelta('3 days')))]
        self.assertTrue(np.isnan(m.inputs(z).loc[key].shared))
        z=x[~(other&x.date.eq(end-pd.Timedelta('13 days')))]
        self.assertTrue(np.isfinite(m.inputs(z).loc[key].shared))

    def test_cut(self):
        x=sample()
        t=x.date.max()-pd.Timedelta('7 days')
        f=run(x,t)[0]
        np.testing.assert_allclose(f,run(x[x.date<t],t)[0],rtol=1e-14)
        x.loc[x.date.ge(t),'rv']*=1e4
        np.testing.assert_allclose(f,run(x,t)[0],rtol=1e-14)
        x.rv*=16
        np.testing.assert_allclose(16*f,run(x,t)[0],rtol=1e-12)

    def test_gamma(self):
        self.assertEqual(m.gamma(np.ones(21),np.ones(21)),0.)
        self.assertEqual(m.gamma(np.ones(25),np.zeros(25)),0.)
        a,b=m.regress(np.ones(22),np.arange(22),np.ones(22))
        self.assertEqual((a,b),(10.5,0.))
        x=np.arange(22)/22
        r=np.exp(1+x)
        g=m.gamma(x,r)
        self.assertAlmostEqual(np.sum(x*(1-r*np.exp(-g*x)))+22*g,0.,places=12)

    def test_incomplete(self):
        x=sample()
        y=x.date.iloc[21]
        x.loc[x.ticker.eq('MTLR')&x.date.eq(y),'rv']=0
        z=m.inputs(x).loc['AFLT']
        self.assertEqual(z.index.min(),y)
        self.assertTrue(z.shared.iloc[:22].isna().all())
        self.assertTrue(np.isfinite(z.shared.iloc[22]))
        v,c,a,_=run(x[x.ticker.ne('MTLR')],x.date.max())
        np.testing.assert_array_equal(v[:,2],c)
        self.assertFalse(a[:,2].any())


if __name__=='__main__':unittest.main()
