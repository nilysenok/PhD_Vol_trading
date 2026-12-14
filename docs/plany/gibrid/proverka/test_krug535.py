import unittest
import krug535 as m
from krug535 import np,pd
from test_krug530 import bars


def sample():
    dates=pd.date_range('2014-01-30',periods=6)
    u=np.array([[1.,-1.,1.]]*6)
    present=np.ones_like(u,dtype=bool)
    signs=np.array([[1.,-1.,1.]]*6)
    return dates,present,u,signs


class Checks(unittest.TestCase):
    def test_strict(self):
        dates,p,u,z=sample()
        out=m.nodes(dates,p,u,z)
        self.assertEqual(out[0,0,2],0)
        self.assertAlmostEqual(out[1,0,2],(4/9)/(23+4/9))
        np.testing.assert_array_equal(out[:,0,1],1.)
        np.testing.assert_array_equal(out[:,1,1],0.)
        np.testing.assert_array_equal(out[:,0,0],2/16)
        np.testing.assert_array_equal(out[0:2,0,3],0.)
        self.assertAlmostEqual(out[2,0,3],2/25)
        np.testing.assert_array_equal(m.replicated(np.array([1.,0.,-.2,-1]),np.array([-.1,2.,-.3,0.])),[0.,0.,-.2,0.])

    def test_gaps(self):
        dates,p,u,z=sample()
        p[1,2]=False
        out=m.nodes(dates,p,u,z)
        self.assertTrue(np.isnan(out[1:3]).all())
        self.assertTrue(np.isfinite(out[3:]).all())
        np.testing.assert_array_equal(out[3:,0,3],0.)

    def test_prices(self):
        x,d=bars()
        x.volume=0.
        x.loc[[0,101,102],'volume']=100
        x.loc[x.index>=102,'open']=3.
        u,z=m.flows(x,d)
        np.testing.assert_allclose(u,[np.nan,-1.,1.])
        np.testing.assert_array_equal(z,[1.,1.,-1.])
        u,z=m.flows(x.drop(index=list(range(28))),d)
        self.assertTrue(np.isnan(z[0]) and np.isnan(u[1]))

    def test_query(self):
        dates,p,u,z=sample()
        query=pd.DataFrame(dict(ticker=m.TICKERS[0],date=[dates[3],dates[3]],h=1))
        def run(d,p,u,z):
            raw=pd.DataFrame(dict(ticker=m.TICKERS[0],date=d,rv=1.,P5=1.,P22=1.,P63=1.))
            m.CLOCKS[id(raw)]=d,m.nodes(d,p,u,z)
            return m.attach(raw,query.assign(B=1.))
        x=run(dates,p,u,z)
        pd.testing.assert_frame_equal(x,run(dates[:3],p[:3],u[:3],z[:3]))
        u[3:]=-.1
        z[3:]=0.
        p[3:]=False
        pd.testing.assert_frame_equal(x,run(dates,p,u,z))

    def test_control(self):
        from test_krug528 import sample as raw_sample
        raw=raw_sample(50)
        raw[m.prior.prior.FLOW]=1.
        t=raw.date.max()
        m.CLOCKS[id(raw)]=(pd.DatetimeIndex(raw.date.unique()),np.full((50,17,4),np.nan))
        p=m.attach(raw,m.control.pairs(raw))
        q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=1))))
        model=m.fit(p,t)
        v,c,d,ok,_=m.predict(q,model)
        a=m.prior.prior.predict(q,model[0])[0][:,1]
        np.testing.assert_array_equal(a,c)
        np.testing.assert_array_equal(c,d)
        np.testing.assert_array_equal(np.repeat(c[:,None],3,1),v)
        self.assertFalse(ok.any())


if __name__=='__main__':unittest.main(verbosity=2)
