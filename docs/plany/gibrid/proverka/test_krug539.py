import unittest
import krug539 as m
from krug539 import np,pd
from test_krug528 import sample
from test_krug538 import Checks


class Markov(unittest.TestCase):
    def test_chain(self):
        z=np.array([5,1,1,2])
        P=m.chain(z,1)
        prior=np.array([1.,3.,2.,1.,1.,1.])/9
        np.testing.assert_allclose(P[2],prior)
        np.testing.assert_allclose(P[1],(np.array([0,1,1,0,0,0])+22*prior)/24)
        self.assertAlmostEqual(m.power(P,1)[5,2],sum(P[5,k]*P[k,2] for k in range(6)))
        np.testing.assert_allclose(m.chain(z,22),1/6)
        S=np.roll(np.eye(6),1,axis=1)
        for h in m.H:self.assertEqual(np.argmax(m.power(S,h)[0]),(h+1)%6)
        np.testing.assert_allclose(m.chain(z,2)[5],(22*np.array([1,2,2,1,1,1])/8+np.eye(6)[1])/23)

    def test_scale(self):
        n,j,a,q,u,v=m.scale(np.array([]),np.array([])).T
        np.testing.assert_array_equal(a,1.)
        np.testing.assert_array_equal(m.adjust(q,1/6,u,v),1.)
        for _,_,a,q,u,v in m.scale(np.array([1.,3.]),np.array([1,0])):
            self.assertEqual(m.adjust(q,q,u,v),1.)
            self.assertAlmostEqual(m.adjust(q,.8,u,v),(.2*u+.8*v)/((1-q)*u+q*v))

    def test_codes(self):
        a=pd.DataFrame({'a':[1]*7,'b':[0,1,1,0,1,1,np.nan],'c':[1,1,1,0,0,1,0]})
        w={k:pd.Series(-1.,index=a.index) for k in a}
        z=m.codes(a,w)
        np.testing.assert_array_equal(z['a'][1],[5,1,2,3,4,1,5])
        np.testing.assert_array_equal(m.codes(a[['c','b','a']],w)['a'][1],z['a'][1])
        np.testing.assert_array_equal(m.codes(a[['a','c']],w)['a'][1],5)
        w['a'][3]=0.
        self.assertEqual(m.codes(a,w)['a'][1][3],0)
        w['a']=w['a'].drop(1)
        self.assertEqual(m.codes(a,w)['a'][1][1],1)

    def test_lag(self):
        s=np.r_[np.ones(12),2.,np.nan]
        a=m.phases(None,s)
        self.assertTrue(np.isnan(a[:11]).all())
        np.testing.assert_array_equal(a[11:],[0,1,np.nan])

    def test_prefix(self):
        raw=sample(65);raw[m.prior.prior.FLOW]=1.
        t=raw.date.max()-pd.Timedelta(days=6)
        rng=np.random.default_rng(42)
        profiles={n:rng.standard_normal((65,4)) for n in m.TICKERS}
        def run(x):
            seq=m.states(x,{n:y[:x.date.nunique()] for n,y in profiles.items()})
            p=m.attach(x,m.control.pairs(x),seq,True)
            f=m.control.features(x,pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=1)))
            q=m.attach(x,f,seq)
            model=m.fit(p,t,seq,True)
            v,c,i,pr,_=m.predict(q,model)
            np.testing.assert_array_equal(c,m.prior.prior.predict(q,model[0])[0][:,1])
            return v,*model[1:],*pr
        ref=run(raw)
        for y in profiles.values():y[58:]=1.
        for data in (raw[raw.date<t].copy(),raw):
            for x,y in zip(run(data),ref):np.testing.assert_array_equal(x,y)


if __name__=='__main__':unittest.main(verbosity=2)
