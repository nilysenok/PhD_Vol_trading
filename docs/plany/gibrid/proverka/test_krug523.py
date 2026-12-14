import unittest
import krug523 as m
from krug523 import np,pd


def bars():
    dates=pd.date_range('2014-06-01',periods=121).delete(56)
    i=np.arange(len(dates))
    return pd.DataFrame(dict(timestamp=np.repeat(dates,2)+pd.to_timedelta([10,11]*120,unit='h'),
                             open=np.tile([94.,100.],120),close=np.column_stack([90.+i%9,100.+i%5]).ravel()))


def sample(b):
    return m.intervals(b).assign(ticker='AFLT').rename_axis('date').reset_index()


def run(b,cut):
    x=sample(b)
    model=m.fit(m.pairs(x),cut)
    query=pd.DataFrame(dict(ticker='AFLT',date=cut,h=[1,5,22]))
    return m.predict(m.states(x,query),model)


class Tests(unittest.TestCase):
    def test_calendar(self):
        x=sample(bars())
        p=m.pairs(x)
        for h in m.H:
            z=p[p.h==h]
            np.testing.assert_array_equal(z.tp,x.date.iloc[h:])
            np.testing.assert_array_equal(z.g,x.g.iloc[h:])
        self.assertTrue(p.loc[p.date.eq(x.date.iloc[22]),'z63'].isna().all())
        self.assertTrue(p.loc[p.date.eq(x.date.iloc[23]),'z63'].notna().all())
        self.assertTrue(np.isnan(x.a.iloc[0]))

    def test_signals(self):
        g=np.full(25,1.);a=np.zeros_like(g)
        a[:4]=[1e18,-1.,-1e18,0.]
        z=m.signs(g,a)
        np.testing.assert_array_equal(z[:4,:2],[[1,0],[-1,0],[-1,0],[0,1]])
        self.assertEqual(z[21,2],-1)
        self.assertTrue(np.isnan(z[20,2]))
        g[4]=np.nan
        self.assertTrue(np.isnan(m.signs(g,a)[21,2]))

    def test_prior(self):
        x=m.matrices(np.array([0]),np.array([[1.,4.,-2.]]))
        np.testing.assert_allclose(x[1],[.25,.25,0.])
        np.testing.assert_allclose(x[6],np.array([6.5,9.5,-2.])/23)
        self.assertLess(x[0,2],0.)
        with self.assertRaises(AssertionError):
            m.matrices(np.array([0]),np.array([[1.,1.,100.]]))

    def test_equal(self):
        b=bars()
        b.loc[::2,'close']=96.
        b.loc[1::2,'close']=100.
        v,c,_,cross,d=run(b,b.timestamp.iloc[178].normalize())
        np.testing.assert_allclose(v,np.tile(c[:,None],3),rtol=1e-13)
        self.assertTrue((cross<0).all() and (v<d).all())

    def test_cut(self):
        b=bars()
        cut=b.timestamp.iloc[168].normalize()
        v=run(b,cut)[0]
        np.testing.assert_array_equal(v,run(b[b.timestamp<cut],cut)[0])
        b[['open','close']]*=128.
        np.testing.assert_array_equal(v,run(b,cut)[0])
        b.loc[b.timestamp.ge(cut),'open']*=3.7
        np.testing.assert_array_equal(v,run(b,cut)[0])

    def test_fallback(self):
        b=bars()
        v,c,_,cross,d=run(b,b.timestamp.iloc[44].normalize())
        self.assertTrue(np.isnan(cross[:,2]).all())
        np.testing.assert_array_equal(v[:,2],c)
        np.testing.assert_array_equal(d[:,2],c)


if __name__=='__main__':unittest.main()
