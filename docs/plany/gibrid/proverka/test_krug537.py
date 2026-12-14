import unittest
from itertools import combinations
import krug537 as m
from krug537 import np,pd
from test_krug528 import sample


class Tests(unittest.TestCase):
    def test_direct(self):
        def generate(seed):
            return np.random.default_rng(seed).integers(0,3,size=(40,17))
        j,u=generate(40),generate(41)
        s=m.signals(j,u)
        for t in range(40):
            for i in range(17):
                js=[k for k in range(17) if k!=i and j[t,k]!=2 and u[t,k]!=2]
                n=len(js)
                if n<2:
                    self.assertTrue(np.isnan(s[t,i]).all())
                    continue
                r=[];v=[];pnone=1.
                for k in js:
                    prev=[a for a in range(t) if j[a,k]<2 and u[a,k]<2]
                    p=(1.+sum(j[a,k] for a in prev))/(2+len(prev))
                    q=(1.+sum(u[a,k] for a in prev))/(2+len(prev))
                    r.append(j[t,k]-p);v.append(u[t,k]-q)
                    pnone*=1-p
                obs=float(any(j[t,k] for k in js))
                p22=sum(a*b for a,b in combinations(r,2))/np.sqrt(n*(n-1)/2)
                p63=sum(a*b for a,b in zip(r,v))/np.sqrt(n)
                np.testing.assert_allclose(s[t,i],[n/16,obs-(1-pnone),p22,p63,obs,1-pnone],atol=1e-14)
        perm=np.random.default_rng(42).permutation(17)
        np.testing.assert_allclose(s[:,perm],m.signals(j[:,perm],u[:,perm]),atol=1e-14,equal_nan=True)

    def test_signs(self):
        j=np.array([[0,0,0,2],[0,2,2,2]])
        s=m.signals(j,j)
        np.testing.assert_allclose(s[0,0],[.125,-.75,.25,.5/np.sqrt(2),0,.75])
        self.assertTrue(np.isnan(s[1]).all())

    def test_current(self):
        x=np.ones((18,17),int);y=x.copy();y[-1,0]=2
        a=m.signals(x,x);b=m.signals(y,y)
        np.testing.assert_array_equal(a[:,0],b[:,0])
        for before,after in zip(m.history(x,x)[1:],m.history(y,y)[1:]):
            np.testing.assert_array_equal(before,after)

    def test_axis(self):
        x=sample(70)
        x.date=x.date-x.date.min()+m.BAD-pd.Timedelta(days=29)
        x[m.prior.FLOW]=np.random.default_rng(80).random((len(x),3))
        dates,cube=m.nodes(x)
        i=m.TICKERS.index('IRAO')
        k=m.TICKERS.index('SBER')
        self.assertEqual(dates[29],m.BAD)
        np.testing.assert_array_equal(cube[29:52,k,0],15/16)
        np.testing.assert_array_equal(cube[29:52,i,0],1.)
        self.assertEqual(cube[52,k,0],1.)

    def test_cut(self):
        x=sample(65)
        x[m.prior.FLOW]=np.random.default_rng(4).random((len(x),3))
        t=x.date.unique()[55]
        def run(raw):
            m.CLOCKS[id(raw)]=m.nodes(raw)
            p=m.attach(raw,m.control.pairs(raw))
            q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=1))))
            model=m.fit(p,t)
            f,c,d,ok,_=m.predict(q,model)
            np.testing.assert_array_equal(c,m.prior.predict(q,model[0])[0][:,1])
            return f
        a=run(x)
        np.testing.assert_array_equal(a,run(x[x.date<t]))
        x.loc[x.date.ge(t),['rv','P22']]=512
        np.testing.assert_array_equal(a,run(x))


if __name__=='__main__':unittest.main(verbosity=2)
