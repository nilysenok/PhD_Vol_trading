import unittest
import krug527 as m
from krug527 import np,pd


def sample():
    dates=pd.date_range('2014-06-01',periods=284)
    raw=pd.MultiIndex.from_product([m.TICKERS,dates],names=['ticker','date']).to_frame(index=False)
    raw['rv']=np.exp(np.random.default_rng(527).normal(size=len(raw)))
    return raw


def run(x,t):
    z=m.inputs(x)
    q=m.queries(x,pd.DataFrame(dict(ticker='AFLT',date=t,h=[1,5,22])),z)
    return m.predict(q,m.fit(m.pairs(x,z),t))


class Tests(unittest.TestCase):
    def test_derivative(self):
        z=np.linspace(-.9,1.3,100)
        r=np.exp(1.7*z)
        for b in (-1.,-.1,0.,.9,1.):
            g=m.estimate(z,r,b)
            grad=(z*(1-r*np.exp(-g*z))).sum()+22*(g-b)
            if abs(g)<1:self.assertAlmostEqual(grad,0.,places=12)
            else:self.assertLessEqual(grad*g,0.)
            self.assertGreaterEqual((r*z*z*np.exp(-g*z)).sum()+22,22)
        self.assertEqual(m.estimate(z,r,0.),m.gamma(z,r))

    def test_newton(self):
        z=np.arange(100)/100
        r=np.linspace(.1,2.4,100)
        b=m.gamma(z,r)
        groups=np.arange(100)//25
        u,w=m.influence(z,r,b,groups)
        for j in range(4):
            keep=groups!=j
            y=r[keep]*np.exp(-b*z[keep])
            grad=np.sum(z[keep]*(1-y))+22*b
            hess=np.sum(y*z[keep]**2)+22
            self.assertAlmostEqual(-grad/hess,u[j],places=14)
            self.assertGreater(u[j]*(m.gamma(z[keep],r[keep])-b),0.)
        self.assertTrue(0<w<1)
        self.assertEqual(m.influence(z,r,1.,groups)[1],0.)
        self.assertEqual(m.influence(z,r,-1.,groups)[1],0.)
        self.assertEqual(m.influence(z,r,b,groups%2)[1],0.)
        self.assertEqual(m.influence(z,np.ones_like(z),0.,groups)[1],0.)

    def test_neighbors(self):
        b=np.arange(51).reshape(17,3)/51
        ok=np.ones_like(b,dtype=bool)
        w=np.ones_like(b)
        x=m.priors(b,ok,w,0,1)
        self.assertLess(x[0],x[3])
        self.assertEqual(x[2],x[3])
        b[0,1]=-1.
        np.testing.assert_array_equal(x,m.priors(b,ok,w,0,1))
        ok[1,2]=False
        y=m.priors(b,ok,w,0,1)
        self.assertEqual(y[0],y[3])
        ok[1:,:]=False
        np.testing.assert_array_equal(m.priors(b,ok,w,0,1),[0,b[0,[0,2]].mean(),0,0])
        ok[0,1]=False
        np.testing.assert_array_equal(m.priors(b,ok,w,0,1),0.)

    def test_equal(self):
        b=np.full((17,3),.25)
        ok=np.ones_like(b,dtype=bool)
        np.testing.assert_allclose(m.priors(b,ok,b,5,2),.25)
        self.assertEqual(m.priors(b,ok,np.zeros_like(b),5,2)[2],0.)

    def test_cut(self):
        x=sample()
        t=pd.Timestamp('2015-03-01')
        f=run(x,t)[0]
        np.testing.assert_allclose(f,run(x[x.date<t],t)[0],rtol=1e-14)
        x.loc[x.date.ge(t),'rv']*=1e4
        np.testing.assert_allclose(f,run(x,t)[0],rtol=1e-14)
        x.rv*=16
        np.testing.assert_allclose(16*f,run(x,t)[0],rtol=1e-12)

    def test_fallback(self):
        x=sample()
        x.rv=1.
        t=pd.Timestamp('2015-03-01')
        X,C,V,D=run(x,t)
        np.testing.assert_array_equal(X,np.tile(C[:,None],3))
        np.testing.assert_array_equal(D,C)
        self.assertTrue((C==V).all())


if __name__=='__main__':unittest.main()
