import unittest
import krug546 as m
from krug546 import np,pd
from test_krug545 import initialize,panel


class Checks(unittest.TestCase):
    def test_derivatives(self):
        rng=np.random.default_rng(16);X=rng.normal(size=(40,5));r=np.exp(rng.normal(size=40));b=rng.uniform(-.2,.2,5)
        _,g=m.objective(X,r,b);H=m.hessian(X,r,b);epsilon=1e-5
        for j in range(5):
            v=np.zeros(5);v[j]=epsilon
            fd=(m.objective(X,r,b+v)[0]-m.objective(X,r,b-v)[0])/(2*epsilon)
            self.assertAlmostEqual(fd,g[j],places=7)
            np.testing.assert_allclose((m.objective(X,r,b+v)[1]-m.objective(X,r,b-v)[1])/(2*epsilon),H[:,j],rtol=1e-8,atol=1e-7)
        self.assertGreaterEqual(np.linalg.eigvalsh(H).min(),22-1e-10)

    def test_duplicate_zero_boundary_and_permutation(self):
        rng=np.random.default_rng(37);x=np.tanh(rng.normal(size=70));X=np.column_stack([x,x,np.zeros(70)])
        r=np.exp(.9*x);b,pg=m.joint(X,r);self.assertLessEqual(pg,2e-12)
        self.assertAlmostEqual(b[0],b[1],places=12);self.assertEqual(b[2],0.)
        order=[2,0,1];bb,pg=m.joint(X[:,order],r)
        np.testing.assert_allclose((X*b).sum(axis=1),(X[:,order]*bb).sum(axis=1),rtol=1e-12,atol=1e-12)
        b,pg=m.joint(np.ones((30,1)),np.ones(30)*1e6);np.testing.assert_array_equal(b,1.)
        b,pg=m.joint(np.ones((30,1)),np.zeros(30));np.testing.assert_array_equal(b,-1.)
        b,pg=m.joint(np.ones((10,2)),np.ones(10));np.testing.assert_array_equal(b,0.);self.assertEqual(pg,0.)

    def test_order_and_joint(self):
        rng=np.random.default_rng(227);X=rng.uniform(-1,1,(80,3));X[:,1]=.9*X[:,0]+.1*X[:,1];r=np.exp(.6*X[:,0]-.2*X[:,2])
        def onepass(order):
            b=np.zeros(3);U=np.ones(80)
            for j in order:b[j]=m.response(X[:,j],r/U,np.ones(80),True);U*=np.exp(b[j]*X[:,j])
            return b
        a=onepass(range(3));b=onepass([2,1,0]);c,pg=m.joint(X,r)
        self.assertGreater(abs((X*a).sum(axis=1)-(X*b).sum(axis=1)).max(),1e-3)
        self.assertLessEqual(m.objective(X,r,c)[0],min(m.objective(X,r,a)[0],m.objective(X,r,b)[0])+1e-12)
        self.assertGreater(m.projected(X,r,a),1e-3)

    def test_interaction_contrast(self):
        values=np.array([[.2,.3,.1,.4,.02],[.4,.1,.2,.3,-.03]])
        change=np.array([1.,-1.,-1.,1.,0.])*.01
        np.testing.assert_allclose(m.transform63(values),m.transform63(values+change),rtol=0,atol=1e-15)

    def test_legacy_controls_maturity_and_profile(self):
        raw,p=panel();initialize(raw,p);cut=raw.date.unique()[60]
        q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        pairs=m.pairs(raw);model=m.fit(pairs,cut);v,C,U,_,_=m.predict(q,model)
        oldv,cc,uu,_,_=m.old.predict(q,model[0]);np.testing.assert_array_equal(C,cc);np.testing.assert_array_equal(U,uu)
        D=m.control_D(q,model)
        altered=pairs.copy();altered.loc[altered.tp.ge(cut),['rv','target_O','target_I']]=999.
        np.testing.assert_array_equal(v,m.predict(q,m.fit(altered,cut))[0])
        bad=q.copy();bad.loc[:,m.CW]=np.nan
        np.testing.assert_array_equal(m.predict(bad,model)[0],np.repeat(D[:,None],3,axis=1))
        np.testing.assert_array_equal(m.predict(q.iloc[[3,1]],model)[0],v[[3,1]])
        self.assertEqual(m.predict(q.iloc[:0],model)[0].shape,(0,3))


if __name__=='__main__':unittest.main(verbosity=2)
