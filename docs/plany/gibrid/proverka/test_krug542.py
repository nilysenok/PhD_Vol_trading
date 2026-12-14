from itertools import combinations
import unittest
import krug542 as m
from krug542 import np,pd
from test_krug528 import sample


def one(valid=True,n=12,votes=(12,12,12,12,12),o=(1,1,1,1,1),u=(0,1,0,0),other=(12,6,3,9)):
    return m.observed(np.array([valid]),np.array([o],bool),np.array([u],bool),np.array([n]),np.array([votes]),np.array([other]))[0]


class Checks(unittest.TestCase):
    def test_manual(self):
        np.testing.assert_allclose(one(),[0,.25,.625,-.5,.125,.03125])
        v=one(votes=(7,7,6,12,12),u=(1,1,1,0))
        self.assertEqual(v[1],.5)
        self.assertEqual(v[4],.25)
        self.assertEqual(v[5],-.0625)

    def test_random_positions(self):
        for n in range(1,9):
            V=np.arange(n)+1
            cases=[(k,z) for k in range(n+1) for z in combinations(range(n),k)]
            U=np.array([[j in z for j in range(n)] for k,z in cases])
            count=len(cases)
            O=np.ones((count,n+1),bool)
            out=m.observed(np.ones(count,bool),O,U,np.full(count,12),12*O,np.tile(V,(count,1)))
            for k in range(n+1):
                np.testing.assert_allclose(out[U.sum(axis=1)==k,4:].mean(axis=0),0.,atol=1e-14)
                if k in (0,n):np.testing.assert_array_equal(out[U.sum(axis=1)==k,4:],0.)

    def test_no_activity(self):
        self.assertTrue(np.isnan(one(n=11)).all())
        self.assertTrue(np.isnan(one(valid=False)).all())
        self.assertTrue(np.isnan(one(votes=(6,6,6,6,6))).all())
        z=one(votes=(7,6,7,6,7))
        self.assertTrue(np.isnan(z[[1,2,4,5]]).all())
        self.assertAlmostEqual(z[3],-7/24)
        z=one(o=(0,0,0,0,0),u=(0,0,0,0))
        np.testing.assert_allclose(z,[1,0,.625,.5,0,0])

    def test_grid(self):
        stamps=m.BAD.normalize()+pd.to_timedelta([600,610,620,640,650,661],unit='min')
        f=pd.DataFrame(dict(timestamp=stamps,open=1.,close=[1,2,1,2,3,4],high=4.,low=1.,volume=[1,1,0,1,1,1]))
        valid,O,U=m.slots(f,pd.DatetimeIndex([m.BAD]),'TEST')
        np.testing.assert_array_equal(O.nonzero()[1],[0,1,4,5])
        np.testing.assert_array_equal(U.nonzero()[1],[0,4])
        np.testing.assert_array_equal(m.slots(f.drop(2),pd.DatetimeIndex([m.BAD]),'TEST')[1],O)
        self.assertFalse(any(x.any() for x in m.slots(f,pd.DatetimeIndex([m.BAD]),'IRAO')))

    def test_prior(self):
        O=np.ones((24,51),bool);O[0]=False
        valid=np.ones(24,bool);valid[2]=False
        a=m.personal_prior(O,valid)
        self.assertEqual(a[0,0],.5)
        self.assertEqual(a[1,0],2/3)
        self.assertEqual(a[22,0],2/23)
        self.assertEqual(a[23,0],1/23)

    def test_self(self):
        raw=sample(1)
        p={name:(np.ones(1,bool),np.ones((1,51),bool),np.ones((1,50),bool)) for name in m.TICKERS}
        p[m.TICKERS[0]][1][:]=False
        p[m.TICKERS[0]][2][:]=False
        t=m.construct(raw,p)
        np.testing.assert_allclose(t[m.TICKERS[0]][0],[1,0,1,.5,0,0])
        self.assertEqual(t[m.TICKERS[1]][0,2],15/16)
        np.testing.assert_array_equal(m.construct(raw,dict(reversed(list(p.items()))))[m.TICKERS[0]],t[m.TICKERS[0]])

    def test_prefix(self):
        raw=sample(60);raw[m.prior.prior.FLOW]=1.
        t=raw.date.max()-pd.Timedelta(days=5)
        rng=np.random.default_rng(42)
        matrices={}
        for name in m.TICKERS:
            O=rng.random((60,51))>.2
            U=O[:,1:]&O[:,:-1]&(rng.random((60,50))>.5)
            matrices[name]=(np.ones(60,bool),O,U)
        def run(x):
            pp={k:tuple(v[:x.date.nunique()] for v in group) for k,group in matrices.items()}
            m.CLOCKS[id(x)]=m.construct(x,pp)
            p=m.attach(x,m.control.pairs(x))
            q=m.attach(x,m.control.features(x,pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=1))))
            model=m.fit(p,t)
            v,c,d,ready,change=m.predict(q,model)
            np.testing.assert_array_equal(c,m.prior.prior.predict(q,model[0])[0][:,1])
            empty=q.copy()
            empty[m.FEATURES]=np.nan
            np.testing.assert_array_equal(m.predict(empty,model)[0],np.repeat(c[:,None],3,1))
            return v,change,q[m.FEATURES].to_numpy()
        ref=run(raw)
        for group in matrices.values():
            for v in group:v[54:]=False
        for data in (raw[raw.date<t].copy(),raw):
            for x,y in zip(run(data),ref):np.testing.assert_array_equal(x,y)


if __name__=='__main__':unittest.main(verbosity=2)
