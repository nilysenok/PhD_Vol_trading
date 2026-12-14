import unittest
import krug544 as m
from krug544 import np,pd
from test_krug543 import Checks
from test_krug541 import fixture


class Shrink(unittest.TestCase):
    def test_zero(self):
        v=np.full(25,.2);r=np.zeros(25);w=np.full(25,.5)
        self.assertAlmostEqual(m.solve(v,r,w,.4),.4-2.5/22)
        self.assertEqual(m.solve(v,r,w*0,.2),.2)
        self.assertEqual(m.solve(0*v,r,w,.3),.3)
        r[0]=1.
        t=m.solve(v,r,w,.4)
        self.assertAlmostEqual((v*w*(1-r*np.exp(-v*t))).sum()+22*(t-.4),0)
        self.assertAlmostEqual(m.solve(v,np.exp(.4*v),w,.4),.4)
        a=np.array([1e-18]);b=np.zeros(1)
        self.assertLess(m.compare_shift(a,b,np.array([2.]))[0],0)
        self.assertEqual(m.compare_shift(a,a,np.array([2.]))[0],0)
    def test_support(self):
        r=np.full((24,3,17),np.nan);r[:,:,:3]=1
        v=np.ones_like(r)*.5
        r[3,1,1]=np.nan
        r[8,1,1:3]=0
        for j,days in [(None,22),(0,24),(1,22),(2,24)]:
            x,y,w,n=m.subset(r,v,None,0,j)
            self.assertEqual(n,days)
            self.assertAlmostEqual(w.sum(),days)
            self.assertAlmostEqual((y*w).sum(),days)
            self.assertEqual(len(y),days*(6 if j is None else 2))
    def test_assignment(self):
        rng=np.random.default_rng(42)
        dates,h,names=np.indices((27,3,17)).reshape(3,-1)
        r=rng.random(len(h));v=rng.random(len(h))-.5
        R,V,b=m.prepare(h,names,dates,v,r,np.ones(len(h)),dates)
        g,d=m.transfer(R,V,b)
        np.testing.assert_allclose(g[:,:,0],g[:,:,1],atol=1e-14)
        np.testing.assert_array_equal(d,27)
        R[:,:,3]=999
        np.testing.assert_array_equal(g[:,3,:],m.transfer(R,V,b)[0][:,3,:])
        ix=rng.permutation(17)
        gp=m.transfer(R[:,:,ix],V[:,:,ix],b[:,ix][:,:,ix])[0]
        np.testing.assert_allclose(gp,m.transfer(R,V,b)[0][:,ix,:],atol=1e-14)
    def test_profiles(self):
        h=np.zeros(4,int);i=np.array([0,1,2,2]);v=np.array([.5,.4,.7,.2])
        r=np.array([10.,1.,2.,3.]);tp=np.array([1,1,1,2])
        R,V,b=m.prepare(h,i,tp,v,r,np.array([.99,1.,1.,1.]),np.array([1,-1,1,2]))
        self.assertAlmostEqual(b[0,0,1],(2*np.sqrt(2)+1)/4)
        x,y,w,n=m.subset(R,V,b,0,0)
        self.assertEqual(n,1)
        self.assertAlmostEqual(w[0]/w[1],b[0,0,1]/b[0,0,2])
        self.assertAlmostEqual((w*y).sum(),1)
        np.testing.assert_array_equal(m.transfer(R,V,b)[0],0)

    def test_episode_window_and_future(self):
        raw,p=fixture();p[m.TICKERS[0]]['flat'][:]=0.;p[m.TICKERS[0]]['flat'][30]=1.
        features,stats=m.construct(raw,p);episode=stats[m.TICKERS[0]]['episode']
        self.assertTrue((episode[:30]==-1).all());self.assertTrue((episode[30:52]==pd.Timestamp(raw.date.unique()[30]).value).all());self.assertTrue((episode[52:]==-1).all())
        cut=raw.date.unique()[40];short=raw.loc[raw.date.lt(cut)];pp={n:{k:v[:40] for k,v in a.items()} for n,a in p.items()}
        fs,ss=m.construct(short,pp)
        for name in m.TICKERS:
            np.testing.assert_array_equal(stats[name]['episode'][:40],ss[name]['episode'])
            np.testing.assert_array_equal(features[name][:40],fs[name])
        for data,ff,st in [(raw,features,stats),(short,fs,ss)]:
            m.CLOCKS[id(data)]=ff;m.EPISODES[id(data)]={n:a['episode'] for n,a in st.items()}
        q=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1));a=m.attach(raw,m.control.features(raw,q));b=m.attach(short,m.control.features(short,q));pd.testing.assert_frame_equal(a,b)
        pairs=m.attach(raw,m.control.pairs(raw));model=m.fit(pairs,cut)
        value=m.predict(a,model)[0]
        np.testing.assert_array_equal(m.predict(a,m.fit(m.attach(short,m.control.pairs(short)),cut))[0],value)
        np.testing.assert_array_equal(m.predict(a.iloc[[6,0]],model)[0],value[[6,0]])
        pairs.loc[pairs.tp.ge(cut),'rv']=999.;pairs.loc[pairs.tp.ge(cut),'episode']=123456789
        np.testing.assert_array_equal(m.predict(a,m.fit(pairs,cut))[0],value)
        self.assertEqual(m.predict(a.iloc[:0],model)[0].shape,(0,3))


if __name__=='__main__':unittest.main(verbosity=2)
