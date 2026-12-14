import unittest
from krug530 import np,pd
import krug530 as m
from test_krug528 import sample


def bars():
    dates=pd.date_range('2014-06-02',periods=3)
    slots=pd.to_timedelta(600+np.arange(51)*10,unit='min')
    t=(dates.to_numpy()[:,None]+slots.to_numpy()).flatten()
    return pd.DataFrame(dict(timestamp=t,open=1.,close=2.,volume=4.,high=2.,low=1.)),dates


class Checks(unittest.TestCase):
    def test_constant(self):
        x,d=bars()
        a=m.signals(x,d)
        np.testing.assert_allclose(a.P5,0,atol=1e-14)
        np.testing.assert_array_equal(a.P63,0.)
        np.testing.assert_array_equal(a.P22.iloc[1:],0.)
        self.assertTrue(m.signals(x.assign(open=2.),d).P5.isna().all())
        self.assertTrue(m.signals(x.assign(volume=0.),d).isna().all().all())

    def test_transport(self):
        x,d=bars()
        x.volume=0.
        x.loc[[0,101,102],'volume']=1.
        np.testing.assert_array_equal(m.signals(x,d).P22.iloc[1:],1.)
        self.assertTrue(m.signals(x.drop(index=0),d).P22.isna().iloc[1])

    def test_cut(self):
        x,d=bars()
        x.loc[x.index%7==0,'close']=1.
        x.volume=1+x.index%9
        expected=m.signals(x,d).iloc[:2]
        pd.testing.assert_frame_equal(expected,m.signals(x.iloc[:102],d[:2]))
        x.loc[102:,'volume']=22
        x[['close','open','high','low']]*=16
        x.volume*=8
        pd.testing.assert_frame_equal(expected,m.signals(x,d).iloc[:2])

    def test_adjacent(self):
        x,d=bars()
        z=x.drop(index=list(range(1,51,2)))
        self.assertTrue(np.isnan(m.signals(z,d).P63.iloc[0]))
        self.assertFalse(np.isnan(m.signals(z,d).P5.iloc[0]))
        self.assertTrue(m.signals(x.iloc[:23],d).isna().all().all())

    def test_root(self):
        s=np.linspace(-1,1,100)
        self.assertEqual(m.estimate(s,np.zeros(100)),0)
        self.assertEqual(m.estimate(np.zeros(100),s**2),0)
        self.assertEqual(m.estimate(s[:12],np.ones(12)),0)
        self.assertEqual(m.estimate(np.ones(100),np.full(100,50.)),1.)
        self.assertEqual(m.estimate(-np.ones(100),np.full(100,50.)),-1.)
        r=np.exp(.9*s)
        b=m.estimate(s,r)
        self.assertAlmostEqual(np.sum(s*(1-r*np.exp(-b*s)))+22*b,0.)

    def test_calendar(self):
        z=sample(51)
        z[m.FLOW]=1.
        z.loc[z.date.eq(z.date.max()-pd.Timedelta(days=1)),'P22']=np.nan
        cut=z.date.max()
        q=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))
        def run(x):
            p=m.control.pairs(x)
            mode=m.fit(m.attach(x,p),cut)
            inp=m.control.features(x,q)
            v,f,d,ok,_=m.predict(m.attach(x,inp),mode)
            np.testing.assert_array_equal(d,v[:,1])
            self.assertFalse(ok[:,1].any())
            ref=m.prior.predict(inp,m.prior.fit(p,cut))[0][:,1]
            np.testing.assert_array_equal(f,ref)
            return v
        v=run(z)
        np.testing.assert_array_equal(v,run(z[z.date<cut]))
        z.loc[z.date>=cut,'rv']=999
        np.testing.assert_array_equal(v,run(z))


if __name__=='__main__':unittest.main(verbosity=2)
