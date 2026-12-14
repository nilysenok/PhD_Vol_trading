import unittest
import krug536 as m
from krug536 import np,pd
from test_krug528 import sample


def synthetic(days=85):
    raw=sample(days)[['ticker','date','rv']]
    raw[m.prior.FLOW]=np.random.default_rng(42).random((len(raw),3))
    return raw


class Tests(unittest.TestCase):
    def test_entropy_mass_and_stationarity(self):
        rng=np.random.default_rng(6)
        a=rng.uniform(.1,.99,(8,17));l=rng.uniform(.01,.99,(8,17));q=rng.uniform(.01,.99,(8,17))
        p=m.balance(a,l,q)
        np.testing.assert_allclose((a*p).sum(axis=1),(a*q).sum(axis=1),rtol=0,atol=1e-12)
        shift=np.log(p/(1-p))-np.log(l/(1-l))
        np.testing.assert_allclose(shift,shift[:,:1]+np.zeros((8,17)),rtol=1e-12,atol=1e-12)
        permutation=rng.permutation(17)
        np.testing.assert_allclose(m.balance(a[:,permutation],l[:,permutation],q[:,permutation]),p[:,permutation],rtol=1e-12,atol=1e-14)
        np.testing.assert_allclose(m.balance(a,l,l),l,rtol=1e-12,atol=1e-14)

    def test_cold_and_classes(self):
        empty=np.array([],int)
        t=m.moments(empty,empty,empty,empty,np.array([],float))
        self.assertEqual(t['a'],2/3);self.assertEqual(t['q'],.5)
        np.testing.assert_array_equal(t['mu'],1.)
        np.testing.assert_array_equal(t['qS'],.5)
        np.testing.assert_array_equal(t['qL'],.5)
        np.testing.assert_array_equal(t['bS'],1.)
        t=m.moments(np.array([1,1,2,3]),np.array([0,2,1,0]),np.array([0,2,1,1]),np.array([0,0,0,1]),np.array([0.,0.,5.,8.]))
        self.assertEqual((t['n'],t['known'],t['events']),(4,3,2))
        self.assertEqual(t['a'],5/7);self.assertEqual(t['q'],3/5)
        A=35/26
        np.testing.assert_allclose(t['mu'],(np.array([0.,13.,0.])+22*A)/(np.array([1,2,1])+22))
        self.assertTrue((t['bS']>0).all())

    def test_source_unknown_and_sync(self):
        raw=synthetic(50)
        raw.P22=0.
        raw.loc[raw.date.eq(raw.date.unique()[30]),'P22']=1.
        raw=m.enrich(raw)
        day=raw.date.unique()[30]
        self.assertTrue(raw.loc[raw.date.eq(day),'sync'].all())
        raw=synthetic(50);raw.P22=0.
        raw.loc[raw.date.eq(day)&raw.ticker.eq(m.TICKERS[0]),'P22']=1.
        raw=m.enrich(raw)
        self.assertFalse(raw.sync.any())
        cut=day+np.timedelta64(1,'D')
        shorter=raw.loc[~(raw.date.eq(day)&raw.ticker.eq(m.TICKERS[0]))].drop(columns=['J','sync'])
        shorter=m.enrich(shorter)
        q=m.attach(shorter,m.control.features(shorter,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        self.assertEqual(q.Lcode.iloc[0],2)
        self.assertTrue(set(['J','sync','tp']).isdisjoint(q.columns))

    def test_partial_requests_and_causality(self):
        raw=synthetic()
        cut=raw.date.max()
        def run(x):
            r=m.enrich(x)
            p=m.pairs(r)
            model=m.fit(p,cut)
            q=m.attach(r,m.control.features(r,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=22))))
            v,c,i,meta,_=m.predict(q,model)
            prior=m.prior.predict(q,model[0])[0][:,1]
            np.testing.assert_array_equal(c,prior)
            empty, *_=m.predict(q.iloc[:0],model)
            self.assertEqual(empty.shape,(0,3))
            pick=[12,2,4]
            vsmall,*_=m.predict(q.iloc[pick],model)
            np.testing.assert_array_equal(vsmall,v[pick])
            q['J']=0;q['sync']=True;q['rv']=999.
            np.testing.assert_array_equal(m.predict(q,model)[0],v)
            return v
        value=run(raw)
        np.testing.assert_array_equal(value,run(raw.loc[raw.date.lt(cut)]))
        raw.loc[raw.date.ge(cut),['rv','P22']]=100.
        np.testing.assert_array_equal(value,run(raw))

    def test_event_metrics_and_false_cost(self):
        q=pd.DataFrame(dict(rv=[1.,2.,3.,5.],J=[0,1,1,2],sync=[False,False,True,False]))
        p=np.array([.2,.19,.3,.2])
        meta=dict(p=np.repeat(p[:,None],3,axis=1),q=np.full(4,.5),size=np.ones((4,3)))
        out=m.events(q,meta,np.ones(4),np.ones(4),np.full((4,3),2.))
        for a in out:
            self.assertEqual([a[k] for k in ('n','known','events','sync','alerts','false')],[4,3,2,1,2,1])
            self.assertAlmostEqual(a['cost'],(np.log(2)-.5)/4)
            self.assertEqual(a['mae'],1.5)


if __name__=='__main__':unittest.main(verbosity=2)
