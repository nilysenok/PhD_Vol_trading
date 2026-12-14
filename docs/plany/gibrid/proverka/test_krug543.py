import unittest
import krug543 as m
from krug543 import np,pd
from test_krug541 import fixture


class Checks(unittest.TestCase):
    def test_scale_invariance(self):
        rng=np.random.default_rng(744)
        W=rng.normal(size=(90,9));s=rng.normal(size=90)*1e-10;r=np.exp(.3*rng.normal(size=90));weights=np.ones(90)
        info=m.projection(W,s);v,ok=m.project(W,s,np.repeat(info[None,:],90,axis=0))
        def forecasts(v):
            target=np.repeat(np.arange(45),2);names=np.tile(['a','b'],45)
            use,rr,ww,days=m.date_target(target,names,r,v)
            ew,episodes=m.episode_weights(np.repeat(np.arange(30),3))
            slopes=[m.response(v,r,weights,True),m.response(v[use],rr,ww,days>=22),m.response(v,r,ew,episodes>=22)]
            return np.exp(np.array(slopes)[None,:]*v[:,None])
        expected=forecasts(v)
        for k in (1e-6,1e6):
            inf=m.projection(W,s*k);vv,_=m.project(W,s*k,np.repeat(inf[None,:],90,axis=0))
            np.testing.assert_allclose(vv,v,rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(forecasts(vv),expected,rtol=1e-12,atol=1e-14)
        self.assertAlmostEqual(info[-2]*1e6,m.projection(W,s*1e6)[-2])

    def test_cold_constant_and_zero(self):
        W=np.arange(90.).reshape(10,9);s=np.arange(10.)
        info=m.projection(W,s);self.assertGreater(info[-2],0.)
        v,_=m.project(W,s,np.repeat(info[None,:],10,axis=0));np.testing.assert_array_equal(v,0.)
        W=np.ones((40,9));s=np.full(40,.3)
        info=m.projection(W,s);self.assertEqual(info[-2],0.)
        np.testing.assert_array_equal(m.project(W,s,np.repeat(info[None,:],40,axis=0))[0],0.)
        self.assertEqual(m.response(np.ones(40),np.zeros(40),np.ones(40),True),-1.)
        self.assertEqual(m.response(np.ones(40),np.ones(40)*100,np.ones(40),True),1.)
        self.assertEqual(m.response(np.ones(40),np.ones(40),np.ones(40),False),0.)

    def test_previous_precision_contract(self):
        from precision541 import synthetic
        synthetic()

    def test_derivatives(self):
        v=np.array([-.7,.2,.9]);r=np.array([.3,1.3,3.]);w=np.array([.5,1.,2.]);g=.12;epsilon=1e-4
        def f(x):return np.sum(w*(r*np.exp(-x*v)+x*v))+11*x*x
        grad=np.sum(w*v*(1-r*np.exp(-g*v)))+22*g
        curvature=np.sum(w*v*v*r*np.exp(-g*v))+22
        self.assertAlmostEqual((f(g+epsilon)-f(g-epsilon))/(2*epsilon),grad,places=7)
        self.assertAlmostEqual((f(g+epsilon)-2*f(g)+f(g-epsilon))/epsilon**2,curvature,places=6)
        gg=m.response(v,r,w,True)
        self.assertAlmostEqual(np.sum(w*v*(1-r*np.exp(-gg*v)))+22*gg,0.,places=12)

    def test_date_and_episode_weights(self):
        tp=np.array([1,1,2,2,3,3,4,4]);names=np.array(['a','b','a','b','a','a','a','b'])
        r=np.array([1.,3.,0.,0.,2.,2.,2.,2.]);v=np.zeros(8)
        use,rr,weights,n=m.date_target(tp,names,r,v)
        np.testing.assert_array_equal(use,[True,True,False,False,False,False,True,True]);self.assertEqual(n,2)
        np.testing.assert_array_equal(rr,[.5,1.5,1.,1.]);np.testing.assert_array_equal(weights,.5)
        np.testing.assert_array_equal(pd.Series(weights).groupby(tp[use]).sum(),1.)
        weight,n=m.episode_weights(np.array([-1,11,11,13,13,13]));self.assertEqual(n,2)
        np.testing.assert_allclose(weight,[0,.5,.5,1/3,1/3,1/3])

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
        np.testing.assert_array_equal(m.predict(a.iloc[[6,0]],model)[0],value[[6,0]])
        pairs.loc[pairs.tp.ge(cut),'rv']=999.;pairs.loc[pairs.tp.ge(cut),'episode']=123456789
        np.testing.assert_array_equal(m.predict(a,m.fit(pairs,cut))[0],value)
        self.assertEqual(m.predict(a.iloc[:0],model)[0].shape,(0,3))


if __name__=='__main__':unittest.main(verbosity=2)
