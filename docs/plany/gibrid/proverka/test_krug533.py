import unittest
import krug533 as m
from krug533 import np,pd
from test_krug528 import sample


class Tests(unittest.TestCase):
    def test_strict(self):
        for v in (1,2,3):
            j,t=m.mark(np.r_[np.zeros(20),1,2,v])
            np.testing.assert_array_equal(j[:-1],2)
            self.assertEqual(j[-1],int(v>1))
            self.assertEqual(t[-1],3 if v>1 else 0)
        j,t=m.mark(np.r_[np.zeros(22),0.,1.,2.,np.nan,np.ones(22),2.])
        np.testing.assert_array_equal(t[22:25],[0,1,2])
        np.testing.assert_array_equal(t[25:-1],4)
        self.assertEqual(t[-1],3)

    def test_empty(self):
        x=np.array([],int)
        out=m.table(x,x,x,x)
        np.testing.assert_allclose(out[:,:4],1.,rtol=1e-14)
        np.testing.assert_allclose(out[:,4:6],.5,rtol=1e-14)
        q=m.table(np.arange(6),np.zeros(6,int),np.zeros(6,int),np.zeros(6))
        self.assertTrue((q>0).all())

    def test_split(self):
        rng=np.random.default_rng(42)
        k=rng.integers(0,6,350)
        t=rng.integers(0,5,350)
        j=np.where(t==0,0,np.where(t==4,2,1))
        r=rng.random(350)
        z=m.table(k,j,t,r)
        for i in range(6):
            use=k==i
            for y in (t,j):
                direct=sum(r[use])/sum(use)
                weighted=sum(np.mean(r[use&(y==a)])*sum(use&(y==a))/sum(use) for a in set(y[use]))
                self.assertAlmostEqual(direct,weighted)
            self.assertAlmostEqual(z[i,0],(sum(r[use])+22*(sum(r)+22)/(len(r)+22))/(sum(use)+22))

    def test_events(self):
        q=pd.DataFrame(dict(rv=[1.,2.,3.,5.],J=[0,1,1,2],phase=[0,1,2,4],tp=[0,1,1,2]))
        a=np.ones(4)
        meta=np.ones((4,5))
        meta[:,0]=[.2,.19,.3,.2]
        out=m.events(q,meta,a,a,np.full((4,3),2.))
        self.assertEqual([out[s] for s in ('n','known','events','dates','continued','alerts','false')],[4,3,2,1,1,2,1])
        self.assertAlmostEqual(out['cost'],(np.log(2)-.5)/4)
        self.assertEqual(out['mae63'],1.5)

    def test_cut(self):
        x=sample(80)
        x[m.prior.FLOW]=np.random.default_rng(42).random((len(x),3))
        cut=x.date.max()
        def run(z):
            raw=m.enrich(z)
            p=m.pairs(raw)
            for h in m.H:
                self.assertEqual(p.loc[p.h.eq(h),'tp'].max(),z.date.max())
            model=m.fit(p,cut)
            q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
            self.assertTrue(set(['J','phase','tp']).isdisjoint(q.columns))
            v,c,d,ok,_=m.predict(q,model)
            u=m.prior.predict(q,model[0])
            np.testing.assert_array_equal(c,u[0][:,1])
            return v
        v=run(x)
        np.testing.assert_array_equal(v,run(x[x.date<cut]))
        x.loc[x.date>=cut,['rv','P22']]=100.
        np.testing.assert_array_equal(v,run(x))


if __name__=='__main__':unittest.main(verbosity=2)
