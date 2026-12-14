import unittest
import krug547 as m
from krug547 import np,pd
from test_krug546 import Checks
from test_krug545 import initialize,panel


class Shift(unittest.TestCase):
    def test_cells(self):
        a,b=5/44,17/44
        x=np.array([[a,a,b,b,0],[.4,.1,.25,.25,0],[.05,.05,.1,.8,0],[.1,.4,.4,.1,0]])
        np.testing.assert_array_equal(m.cells(x),[0,3,1,2])
        c=np.tile(np.arange(4),20)
        w,ok=m.density(c,np.arange(80)>=40)
        np.testing.assert_array_equal(w,1)
        w,ok=m.density(c,c>0)
        self.assertAlmostEqual(w.sum(),80)
        self.assertTrue(w[0]<w[1])
        np.testing.assert_array_equal(m.density(c,np.arange(80)<21)[0],1)
        self.assertFalse(m.density(c%3,np.arange(80)<21)[1][-1])

    def test_optimizer(self):
        rng=np.random.default_rng(59)
        X=rng.normal(size=(500,5))
        X[:,2]=0.
        y=rng.exponential(size=len(X))
        w=rng.integers(1,4,size=len(X))
        b,pg=m.optimize(X,y,w)
        self.assertLess(pg,1e-11)
        self.assertAlmostEqual(b[2],0.)
        j=m.optimize(np.repeat(X,w,axis=0),np.repeat(y,w),np.ones(w.sum()))[0]
        np.testing.assert_allclose(b,j,atol=1e-12)
        for val,expected in [(1e6,1),(0.,-1)]:
            b,pg=m.optimize(np.ones((40,1)),np.full(40,val),np.ones(40))
            self.assertEqual(b[0],expected)

    def test_score(self):
        v=np.tile([-.4,.1,.5],40)
        n=len(v);a=np.arange(n)<n//2;b=~a
        r=np.exp(v);c=np.arange(n)%4
        g,mean,mask,gain,mass=m.score(c,v,r,a,b)
        self.assertGreater(g,0);self.assertLess(gain,-1e-12)
        self.assertEqual(mass,60)
        self.assertAlmostEqual(g,m.score(c,v,r*np.where(a,3.,.5),a,b)[0])
        self.assertEqual(m.score(c,v,r*0.,a,b)[0],0.)
        self.assertEqual(m.score(c,v*0.,r,a,b)[0],0.)
        self.assertEqual(m.score(a.astype(int),v,r,a,b)[0],0.)
        self.assertEqual(m.score(c,v,np.where(a,r,1/r),a,b)[0],0.)

    def test_spacing(self):
        p=np.arange(44,-1,-22);x=np.zeros((45,5))
        y=m.trust(x,x[p],p)
        self.assertAlmostEqual(y[22],2/3)
        self.assertAlmostEqual(y[21],1/2)
        np.testing.assert_array_equal(m.trust(x,x[p]),.75)
        np.testing.assert_array_equal(m.trust(x,x[:0]),0.)
        d=1.2;j=.5;rv=2.
        f=1/((1-y)/d+y/j)
        self.assertTrue((m.loss(rv,f)<=(1-y)*m.loss(rv,d)+y*m.loss(rv,j)+1e-14).all())

    def test_prefix(self):
        raw,p=panel(360);initialize(raw,p);cut=raw.date.unique()[331]
        q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        pairs=m.pairs(raw);model=m.fit(pairs,cut);x,c,j,_,_=m.predict(q,model)
        old=m.old.fit(pairs,cut)
        np.testing.assert_array_equal(c,m.old.predict(q,old)[1])
        altered=pairs.copy();altered.loc[altered.tp.ge(cut),['rv','target_O','target_I']]=999.
        np.testing.assert_array_equal(x,m.predict(q,m.fit(altered,cut))[0])
        short=raw[raw.date<cut].copy()
        pp={n:{k:vals[:331] for k,vals in g.items()} for n,g in p.items()}
        initialize(short,pp)
        q0=m.attach(short,m.control.features(short,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        np.testing.assert_array_equal(x,m.predict(q0,m.fit(m.pairs(short),cut))[0])
        bad=q.copy();bad.loc[:,m.CW]=np.nan
        np.testing.assert_array_equal(m.predict(bad,model)[0],np.repeat(m.control_D(q,model)[:,None],3,1))


if __name__=='__main__':unittest.main(verbosity=2)
