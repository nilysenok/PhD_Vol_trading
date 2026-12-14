import unittest
import krug524 as m
from krug524 import np,pd
from test_krug522 import sample


def grid(x):
    return pd.DataFrame(np.exp(np.random.default_rng(42).standard_normal((len(x),51))*.01),index=x.date)


def forward(x,g,cut):
    z=x.join(m.flags(g),on='date')
    model=m.fit(m.pairs(z),cut)
    query=pd.DataFrame(dict(ticker='AFLT',date=cut,h=[1,5,22]))
    return m.predict(m.states(z,query),model)


class Tests(unittest.TestCase):
    def test_constant(self):
        self.assertTrue(np.isnan(m.shape(np.ones(51))).all())
        x=sample()
        g=grid(x)
        g.iloc[:]=g.iloc[0].to_numpy()
        g.iloc[0]=1.
        g.iloc[1,30]=np.nan
        f=m.flags(g)
        self.assertTrue(f.iloc[:22].isna().all().all())
        self.assertTrue(f.iloc[22:].eq(0).all().all())

    def test_clock(self):
        for j in (1,50):
            p=np.ones(51)
            p[j:]=2
            np.testing.assert_allclose(m.shape(p),[2,.02,0,j/50])
            np.testing.assert_allclose(m.shape(p*8)[1:],m.shape(p)[1:])
        p=2.**(np.arange(51)%2)
        np.testing.assert_allclose(m.shape(p),[1,0,1,.51])

    def test_missing(self):
        x=sample()
        g=grid(x)
        g.iloc[89,15]=np.nan
        a,c,_,d,ok=forward(x,g,x.date.iloc[90])
        self.assertFalse(ok.any())
        np.testing.assert_array_equal(a,d)
        np.testing.assert_array_equal(a,np.repeat(c[:,None],3,1))

    def test_frozen(self):
        x=sample()
        g=grid(x)
        g.iloc[:]=g.iloc[0].to_numpy()
        a,c,_,d,ok=forward(x,g,x.date.iloc[94])
        self.assertTrue(ok.all())
        np.testing.assert_allclose(a,d,rtol=0,atol=0)

    def test_cut(self):
        x=sample()
        g=grid(x)
        cut=x.date.iloc[80]
        a=forward(x,g,cut)[0]
        np.testing.assert_array_equal(a,forward(x[x.date<cut],g[g.index<cut],cut)[0])
        x.loc[x.date.ge(cut),m.previous522.FIELDS]*=543
        g.loc[cut:]=2
        np.testing.assert_array_equal(a,forward(x,g,cut)[0])

    def test_control(self):
        x=sample()
        g=grid(x)
        cut=x.date.iloc[80]
        p=m.previous522
        c=p.predict(p.states(x,pd.DataFrame(dict(ticker='AFLT',date=cut,h=[1,5,22]))),p.fit(p.pairs(x),cut))[0][:,0]
        np.testing.assert_allclose(c,forward(x,g,cut)[1],rtol=1e-14)


if __name__=='__main__':unittest.main(verbosity=2)
