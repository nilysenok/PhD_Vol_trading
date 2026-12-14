import unittest
import krug529 as m
from krug529 import np,pd


def naive(z,l,u):
    bounds=sorted(set([0.,*l,*u,np.inf]))
    def cost(b):
        p=np.clip(b,l,u)
        return np.sum(z/p+np.log(p))+17*(1/b+np.log(b))
    candidates={}
    for left,right in zip(bounds,bounds[1:]):
        sample=(left+right)/2 if np.isfinite(right) else 2*left+1
        inside=(l<sample)&(u>sample)
        b=min(right,max(left,(z[inside].sum()+17)/(inside.sum()+17)))
        candidates[b]=cost(b)
    return min(b for b,c in candidates.items() if c<=min(candidates.values())+1e-10)


def run(x,t):
    p=m.five(x,m.control.pairs(x))
    q=m.five(x,m.control.features(x,pd.DataFrame(dict(ticker='AFLT',date=t,h=[1,5,22]))))
    return m.predict(q,m.fit(p,t))


class Tests(unittest.TestCase):
    def test_sweep(self):
        rng=np.random.default_rng(530)
        for n in range(1,53):
            z=np.exp(rng.normal(size=n))
            z[::4]=0
            lo,hi=np.sort(rng.choice([.001,.4,.7,1.,1.4,1.8,1000],size=(2,n)),axis=0)
            self.assertAlmostEqual(m.projected(z,lo,hi),naive(z,lo,hi),places=11)

    def test_empty_and_fixed(self):
        z=np.array([])
        self.assertEqual(m.projected(z,z,z),1.)
        w=np.array([.01,.5,.5,1.6,2.,5.,15.])
        self.assertEqual(m.projected(np.arange(7.),w,w),1.)
        x=np.array([1.2,1.4,1.7,1.9])
        self.assertAlmostEqual(m.projected(x,np.zeros_like(x)+.1,np.zeros_like(x)+9.),(x.sum()+17)/21,places=14)

    def test_tie(self):
        z=np.array([1+1.8e-5])
        b=m.projected(z,np.array([1.]),np.array([2.]))
        self.assertEqual(b,1.)
        self.assertGreater(m.projected(1.1*z,np.array([1.]),np.array([2.])),1.)

    def test_cut(self):
        dates=pd.date_range('2014-06-01',periods=122)
        x=pd.MultiIndex.from_product([m.TICKERS,dates],names=['ticker','date']).to_frame(index=False)
        x=x[~(x.ticker.eq('AFLT')&x.date.eq(dates[98]))].copy()
        x['rv']=np.exp(np.random.default_rng(316).normal(size=len(x)))
        t=dates[100]
        f=run(x,t)[0]
        np.testing.assert_array_equal(f,run(x[x.date<t],t)[0])
        x.loc[x.date.ge(t),'rv']*=1e4
        np.testing.assert_array_equal(f,run(x,t)[0])
        x.rv*=16
        np.testing.assert_allclose(16*f,run(x,t)[0],rtol=1e-12)

    def test_lags(self):
        t=pd.date_range('2014-06-01',periods=31).delete(20)
        x=pd.DataFrame(dict(ticker='AFLT',date=t,rv=np.arange(1.,31.)))
        p=m.five(x,m.control.pairs(x))
        self.assertTrue(p.loc[p.date.eq(t[21]),'B5'].isna().all())
        self.assertTrue(p.loc[p.date.eq(t[22]),'B5'].eq(20.).all())
        model=m.fit(p,t[20])
        for h in m.H:self.assertEqual(model[h][2],(1.,1.,1.))

    def test_projection(self):
        q=pd.DataFrame(dict(ticker='AFLT',B=[1.,1.,1.],B5=[.4,1.,.1],h=1))
        model={1:(np.full(17,.2),np.zeros(17),(1.2,3.,1.8))}
        v,c,d,u,flags=m.predict(q,model)
        np.testing.assert_array_equal(flags[:,0],[True,True,False])
        np.testing.assert_allclose(v[:,1],[.6,1.,.24])
        np.testing.assert_allclose(d,[.4,1.,.2])
        np.testing.assert_allclose(u[:,1],[.6,.6,.24])


if __name__=='__main__':unittest.main()
