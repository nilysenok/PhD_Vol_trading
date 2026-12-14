import unittest
import krug531 as m
from krug531 import np,pd
from test_krug528 import sample


class Tests(unittest.TestCase):
    def test_strict(self):
        a=m.spells(np.zeros(50))
        self.assertTrue(np.isnan(a[:21]).all())
        self.assertTrue(np.isnan(a[21,:2]).all())
        np.testing.assert_array_equal(a[21:,2],0)
        np.testing.assert_array_equal(a[22:],0)
        b=m.spells([1.]*23)
        np.testing.assert_allclose(b[-1],[0.,0.,1/22])

    def test_missing(self):
        a=m.spells([0]*22+[1,np.nan]+[0]*22+[1])
        self.assertTrue(np.isnan(a[23:45,:2]).all())
        np.testing.assert_array_equal(a[45],[np.nan,np.nan,0])
        np.testing.assert_array_equal(a[-1],[.5,0.,1])

    def test_end(self):
        a=m.spells([0]*22+[1,1,1,0,1,0])
        np.testing.assert_allclose(a[22:25,0],[.5,2/3,.75])
        np.testing.assert_allclose(a[26,1],(22*2/5)/23-2/5)
        np.testing.assert_allclose(a[26,2],.25)
        b=m.spells([0]*22+[1,0,1])
        np.testing.assert_allclose(b[-1,1],(1+22*2/3)/23-2/3)

    def test_naive(self):
        source=np.random.default_rng(42).integers(0,8,200).astype(float)
        source[65]=np.nan
        out=m.spells(source)
        known=[]
        trial={}
        for i,v in enumerate(source):
            a=bool(v>np.median(source[i-22:i])) if i>=22 and np.isfinite(source[i-22:i+1]).all() else None
            if known and known[-1] and a is not None:
                j=0
                for item in reversed(known):
                    if not item:break
                    j+=1
                trial.setdefault(j,[]).append(int(not a))
            known.append(a)
            if a:
                j=0
                for item in reversed(known):
                    if not item:break
                    j+=1
                x=sum(trial.values(),[])
                u=trial.get(j,[])
                p=(1+sum(x))/(len(x)+2)
                self.assertAlmostEqual(out[i,1],(sum(u)+22*p)/(len(u)+22)-p)
                self.assertAlmostEqual(out[i,0],j/(j+1))

    def test_cut(self):
        x=sample(80)
        x[m.prior.FLOW]=np.random.default_rng(42).random((len(x),3))
        cut=x.date.max()
        def run(z):
            raw=m.enrich(z)
            model=m.fit(m.attach(raw,m.control.pairs(raw)),cut)
            q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
            v,c,d,ok,_=m.predict(q,model)
            u=m.prior.predict(q,model[0])
            np.testing.assert_array_equal(d,u[0][:,1])
            np.testing.assert_array_equal(c,u[2])
            np.testing.assert_array_equal(q.P22,raw.loc[raw.date.eq(cut-pd.Timedelta(days=1)),'P22'])
            return v
        v=run(x)
        np.testing.assert_array_equal(v,run(x[x.date<cut]))
        x.loc[x.date.ge(cut),['rv','P22']]=100.
        np.testing.assert_array_equal(v,run(x))

    def test_ridge(self):
        x=np.ones((40,2))
        s=np.ones(40)
        a=m.estimate(x,s,s)
        np.testing.assert_array_equal(a[4:],0.)
        x[:]=np.nan
        np.testing.assert_array_equal(m.estimate(x,s,s),0.)


if __name__=='__main__':unittest.main(verbosity=2)
