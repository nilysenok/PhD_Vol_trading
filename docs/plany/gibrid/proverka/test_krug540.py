import unittest
import krug540 as m
from test_krug539 import Markov
from krug539 import np,pd
from test_krug528 import sample
from test_krug538 import Checks


class Support(unittest.TestCase):
    def test_support(self):
        for a,b in [(1,1),(2,4),(0,3),(4,2),(3,3)]:
            with self.assertRaises(ValueError):
                list(m.laws({'x':np.array([a,b])}))
        for path in [[],[5],[5,1,2,2,2,3,4,0]]:
            (_,s,d,g),=m.laws({'x':np.array(path,int)})
            self.assertEqual(s[1,1],0)
            self.assertGreater((s@s)[1,1],0)
            for x in (s,d,g):
                np.testing.assert_allclose(x.sum(1),1)
                np.testing.assert_allclose(m.power(x,22).sum(1),1)
            np.testing.assert_allclose(g,s)
            self.assertTrue(np.all(d[[2,6],2]==0))
            self.assertTrue(np.all(d[[0,1,3,4,5],6]==0))

    def test_age(self):
        z=np.array([5,1,2,2,2,5,2,2,3])
        np.testing.assert_array_equal(m.extend(z),[5,1,2,6,6,5,2,6,3])
        _,s,d,g=next(m.laws({'x':z}))
        np.testing.assert_allclose(d[1,:6],s[1])
        np.testing.assert_allclose(d[5,:6],s[5])

    def test_peers(self):
        a=np.array([0,1,2,3,0])
        b=np.array([0,4,0,4])
        c=np.array([1,0,4])
        _,s,d,g=next(m.laws(dict(a=a,b=b,c=c)))
        # Personal marginal counts to 0,1,4,5 with added units: 2,2,1,1.
        u=np.array([2,2,0,0,1,1])/6
        v=(22*u+np.array([0,0,0,0,3,0]))/25
        np.testing.assert_allclose(g[0],(22*v+np.eye(6)[1])/23)
        np.testing.assert_allclose(g[2],s[2])
        rev=list(m.laws(dict(c=c,b=b,a=a)))[-1][-1]
        np.testing.assert_array_equal(g,rev)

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
