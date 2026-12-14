import unittest
import krug538 as m
from krug538 import np,pd
from test_krug528 import sample


def arrays(days=40,direction=1):
    cl=np.broadcast_to(100*np.exp(direction*.01*np.arange(51)),(days,51)).copy()
    return cl/np.exp(.01),cl,cl*np.exp(.02),cl/np.exp(.02),10/cl


class Checks(unittest.TestCase):
    def test_formula_and_retention(self):
        a=arrays()
        v=m.slot_features(*a)
        self.assertTrue(np.isnan(v[:11]).all())
        np.testing.assert_allclose(v[11:],np.broadcast_to([0.,-.6,0.,.2],v[11:].shape),rtol=0,atol=2e-14)
        reverse=m.slot_features(*arrays(direction=-1))
        np.testing.assert_allclose(reverse[11:,3],-.2,rtol=0,atol=2e-14)
        flat=list(arrays());flat[1][:]=100;flat[0][:]=100
        flat[2][:]=102;flat[3][:]=98;flat[4][:]=.1
        v=m.slot_features(*flat)
        np.testing.assert_array_equal(v[11:,3],0.)
        np.testing.assert_array_equal(v[11:,1],-1.)

    def test_pairs_and_slots(self):
        a=list(arrays())
        for x in a:x[-1,25:]=np.nan
        self.assertTrue(np.isfinite(m.slot_features(*a)[-1]).all())
        for x in a:x[-1,12]=np.nan
        self.assertTrue(np.isnan(m.slot_features(*a)[-1]).all())
        a=list(arrays())
        for x in a:x[:11,0:28]=np.nan
        self.assertTrue(np.isnan(m.slot_features(*a)[11]).all())
        self.assertTrue(np.isfinite(m.slot_features(*a)[22]).all())
        a=list(arrays());a[4][-1]=0.
        self.assertTrue(np.isnan(m.slot_features(*a)[-1]).all())

    def test_scaling_and_prefix(self):
        a=list(arrays());a[4][-1]*=.5
        base=m.slot_features(*a)
        scaled=[x*37 if j<4 else x*19 for j,x in enumerate(a)]
        np.testing.assert_allclose(m.slot_features(*scaled),base,rtol=1e-12,atol=1e-14,equal_nan=True)
        np.testing.assert_array_equal(base[:25],m.slot_features(*(x[:25] for x in a)))
        for x in a:x[25:]*=7
        np.testing.assert_array_equal(base[:25],m.slot_features(*a)[:25])
        expected=(.75/(1+.75))*((1-.5)/(1+.5))
        self.assertAlmostEqual(base[-1,2],expected)

    def test_query_causality_and_no_fallback(self):
        dates=pd.date_range('2014-01-01',periods=35)
        query=pd.DataFrame(dict(ticker=m.TICKERS[0],date=[dates[25],dates[25]],h=1,B=1.))
        def run(d,p):
            raw=pd.DataFrame(dict(ticker=m.TICKERS[0],date=d,rv=1.,P5=1.,P22=1.,P63=1.))
            m.CLOCKS[id(raw)]={m.TICKERS[0]:p}
            return m.attach(raw,query)
        f=m.slot_features(*arrays(35));v=run(dates,f)
        pd.testing.assert_frame_equal(v,run(dates[:25],f[:25]))
        f[25:]=999
        pd.testing.assert_frame_equal(v,run(dates,f))
        f[24]=np.nan
        self.assertTrue(run(dates,f)[['breadth',*m.COLS]].isna().all().all())

    def test_control_and_queries(self):
        raw=sample(50);raw[m.prior.prior.FLOW]=1.
        t=raw.date.max()
        m.CLOCKS[id(raw)]={n:np.full((50,4),np.nan) for n in m.TICKERS}
        p=m.attach(raw,m.control.pairs(raw))
        q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=1))))
        model=m.fit(p,t)
        v,c,d,ok,_=m.predict(q,model)
        np.testing.assert_array_equal(m.prior.prior.predict(q,model[0])[0][:,1],c)
        np.testing.assert_array_equal(c,d)
        np.testing.assert_array_equal(np.repeat(c[:,None],3,1),v)
        self.assertFalse(ok.any())
        pick=[3,8,2]
        np.testing.assert_array_equal(m.predict(q.iloc[pick],model)[0],v[pick])
        self.assertEqual(m.predict(q.iloc[:0],model)[0].shape,(0,3))
        rng=np.random.default_rng(59)
        m.CLOCKS[id(raw)]={n:rng.uniform(-.5,.5,(50,4)) for n in m.TICKERS}
        p=m.attach(raw,m.control.pairs(raw))
        q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=1))))
        value=m.predict(q,m.fit(p,t))[0]
        p.loc[p.tp.ge(t),'rv']=999.
        np.testing.assert_array_equal(m.predict(q,m.fit(p,t))[0],value)



if __name__=='__main__':unittest.main(verbosity=2)
