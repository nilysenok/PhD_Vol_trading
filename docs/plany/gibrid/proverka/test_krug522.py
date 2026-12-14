import unittest
import krug522 as m
from krug522 import np,pd


def sample(equal=False):
    t=pd.date_range('2014-06-01',periods=121).delete(56)
    i=np.arange(len(t))
    first=(1+i%3).astype(float)
    second=first*2 if equal else (1+(4-i)%5).astype(float)
    g=pd.DataFrame(dict(ticker='AFLT',date=t,rv=first+second,O=first,I=second,M=first,L=second,E=0.,W=0.))
    return g


def predict(x,date):
    cut=pd.Timestamp(date)
    model=m.fit(m.pairs(x),cut)
    query=pd.DataFrame(dict(ticker='AFLT',date=cut,h=[1,5,22]))
    return m.predict(m.states(x,query),model)


class Tests(unittest.TestCase):
    def test_calendar(self):
        x=sample()
        p=m.pairs(x)
        for h in m.H:
            z=p[p.h==h]
            np.testing.assert_array_equal(z.tp,x.date.iloc[h:])
            np.testing.assert_array_equal(z.O,x.O.iloc[h:])
        self.assertTrue(p.loc[p.date.eq(x.date.iloc[21]),'B'].isna().all())
        self.assertTrue(p.loc[p.date.eq(x.date.iloc[22]),'B'].gt(0).all())

    def test_signals(self):
        x=sample()
        f,c,v,mixed,_=predict(x,x.date.iloc[90])
        self.assertTrue(mixed[:,0].all())
        self.assertTrue((abs(f[:,0]-f[:,2])>1e-8).any())
        self.assertTrue((f>0).all())

    def test_equal(self):
        x=sample(True)
        x['E']=x.I/4
        x['W']=x.I/4
        x['L']=x.I/2
        f,c,v,mixed,_=predict(x,x.date.iloc[90])
        self.assertFalse(mixed.any())
        np.testing.assert_allclose(f,np.repeat(c[:,None],3,1),rtol=1e-13)

    def test_cut(self):
        x=sample()
        cut=x.date.iloc[87]
        g=predict(x,cut)[0]
        np.testing.assert_allclose(g,predict(x[x.date<cut],cut)[0],rtol=0,atol=0)
        x.loc[x.date.ge(cut),m.FIELDS]*=999
        np.testing.assert_allclose(g,predict(x,cut)[0],rtol=0,atol=0)

    def test_zero_and_scale(self):
        x=sample()
        x.loc[34,m.FIELDS]=0.
        p=m.pairs(x)
        cut=x.date.iloc[95]
        model=m.fit(p,cut)
        self.assertEqual(model[0]['zeros'],3)
        self.assertLess(model[0]['max_tp'],cut)
        g=predict(x,cut)[0]
        x[m.FIELDS]*=8
        np.testing.assert_allclose(g*8,predict(x,cut)[0],rtol=1e-12)

    def test_cold(self):
        x=sample()
        f,c,v,_,_=predict(x,x.date.iloc[22])
        np.testing.assert_allclose(f,np.repeat(v[:,None],3,axis=1))
        np.testing.assert_allclose(c,v)


if __name__=='__main__':unittest.main(verbosity=2)
