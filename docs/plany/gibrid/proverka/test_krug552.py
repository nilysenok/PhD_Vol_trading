"""K555 synthetic proof and solver tests, no real data."""
import numpy as np
import pandas as pd
import krug552 as a


def test_qlike_difference_at_zero():
    F=np.array([[1.,2.,4.],[1.,2.,4.]])
    Y=np.array([0.,3.]);g,aa=a.geometry(F)
    np.testing.assert_allclose(g+Y[:,None]/F[:,[0]]*aa,a.old.relative(Y,F)[:,1:],rtol=1e-12,atol=1e-14)


def test_projection_pythagorean_and_zero_direction():
    rng=np.random.default_rng(42);F=np.exp(rng.normal(size=(100,3)));g,aa=a.geometry(F)
    d=rng.normal(size=(100,2));y=rng.uniform(0,5,100);truth=g+y[:,None]*aa
    p=a.project_ray(d,g,aa)
    assert (np.sum((p-truth)**2,axis=1)<=np.sum((d-truth)**2,axis=1)+1e-11).all()
    np.testing.assert_array_equal(a.project_ray(np.ones((2,2)),np.zeros((2,2)),np.zeros((2,2))),0.)
    F=np.array([[1.,1.+1e-14,1.-1e-14]]);g,aa=a.geometry(F)
    assert np.isfinite(a.project_ray(np.array([[2.,-3.]]),g,aa)).all()


def test_projection_can_worsen_decision():
    F=np.array([[1.,2.,4.]]);g,aa=a.geometry(F);d=np.array([[5.,-1.]])
    p=a.project_ray(d,g,aa)
    old=a.old.first_min(np.column_stack([np.zeros(1),d])).item();new=a.old.first_min(np.column_stack([np.zeros(1),p])).item()
    assert old==2 and new==0
    Y=np.array([4.]);before=a.old.loss(Y,F[:,old]);after=a.old.loss(Y,F[:,new]);assert after>before


def test_weighted_error_identity():
    g=np.array([[.2,-.4],[.3,.7]]);aa=np.array([[-.1,.5],[-.7,.3]])
    y=np.array([.5,2.]);r=np.array([-2.,3.])
    lhs=np.sum(((g+r[:,None]*aa)-(g+y[:,None]*aa))**2,axis=1)
    np.testing.assert_allclose(lhs,np.sum(aa**2,axis=1)*(r-y)**2,rtol=1e-12,atol=1e-14)


def test_gradient_hessian_and_KKT():
    rng=np.random.default_rng(44);X=np.column_stack([np.ones(70),rng.normal(0,.3,(70,3))]);y=np.exp(X@np.array([.2,-.3,.1,.4]));b=np.array([.1,.2,-.1,.1])
    _,g=a.objective(X,y,b);step=1e-6
    finite=np.array([(a.objective(X,y,b+np.eye(4)[j]*step)[0]-a.objective(X,y,b-np.eye(4)[j]*step)[0])/(2*step) for j in range(4)])
    np.testing.assert_allclose(g,finite,rtol=1e-7,atol=1e-7)
    H=X.T@(y[:,None]*np.exp(-(X@b))[:,None]*X)+22*np.eye(4)
    assert np.linalg.eigvalsh(H).min()>=22-1e-10
    solution,pg=a.optimize(X,y);assert pg<=1e-9 and (abs(solution)<=1).all()
    b,pg=a.optimize(np.ones((50,1)),np.ones(50)*100);assert b[0]==1 and pg==0
    b,pg=a.optimize(np.ones((50,1)),np.zeros(50));assert b[0]==-1 and pg==0


def test_QR_normal_equation_and_extreme_weights():
    rng=np.random.default_rng(52);X=np.column_stack([np.ones(100),rng.normal(size=(100,3))]);y=rng.uniform(0,3,100)
    w=rng.uniform(.1,2,100);b,err=a.weighted(X,y,w)
    expected=np.linalg.solve(X.T@(w[:,None]*X)+22*np.eye(4),X.T@(w*(y-1)))
    np.testing.assert_allclose(b,expected,rtol=1e-12,atol=1e-14)
    b,err=a.weighted(X,y,np.geomspace(1e-15,1e15,100));assert np.isfinite(b).all() and err<=1e-10
    b,err=a.weighted(X,y,np.zeros(100));np.testing.assert_array_equal(b,0.)


def test_extended_design_uses_S_statistics_and_scale():
    rng=np.random.default_rng(60);F=np.exp(rng.normal(size=(50,3)));q=pd.DataFrame(dict(u549=rng.normal(size=50),v549=rng.normal(size=50)))
    W=a.extended(q,F);R=a.old.relative(np.ones(50),F);reg=a.old.regression(W,R)
    X=a.design(W,reg);np.testing.assert_allclose(X[:,1:].mean(axis=0),0.,atol=1e-14)
    assert X.shape==(50,8)
    g,aa=a.geometry(F);gs,aas=a.geometry(1e8*F)
    np.testing.assert_allclose(g,gs,rtol=1e-12,atol=1e-14);np.testing.assert_allclose(aa,aas,rtol=1e-12,atol=1e-14)
    assert a.old.first_min(np.zeros(3))==0


def test_two_stage_strict_maturity_and_zero_retention(monkeypatch):
    from test_krug549 import train_sample
    monkeypatch.setattr(a.old.earlier,'legacy_fit',lambda p,c:None)
    p=train_sample();cut=pd.Timestamp('2016-01-01');tau=cut-pd.Timedelta(days=126)
    p['h']=22;p['tp']=p.date+pd.Timedelta(days=22)
    A=p.tp.lt(tau);S=p.date.ge(tau)&p.tp.lt(cut)
    gap=p.date.lt(tau)&p.tp.ge(tau)&p.tp.lt(cut)
    p.loc[A,'rv']=0.
    fitted=a.fit(p,cut)
    assert fitted[1][2,0]==A.sum() and fitted[2][2,0]==S.sum()
    np.testing.assert_array_equal(fitted[3][2,0],np.full(3,22/(22+A.sum())))
    changed=p.copy();changed.loc[gap|p.tp.ge(cut),'rv']=1e9
    other=a.fit(changed,cut)
    np.testing.assert_array_equal(fitted[3],other[3])
    for i in range(1,7):
        x,y=fitted[4][(22,a.TICKERS[0])][i],other[4][(22,a.TICKERS[0])][i]
        if i<=2:
            for xx,yy in zip(x,y):
                for xxx,yyy in zip(xx,yy):np.testing.assert_array_equal(xxx,yyy)
        else:np.testing.assert_array_equal(x,y)
    truncated=a.fit(p[p.tp.lt(cut)],cut)
    for i in range(3,7):np.testing.assert_array_equal(fitted[4][(22,a.TICKERS[0])][i],truncated[4][(22,a.TICKERS[0])][i])


def test_query_targets_not_required_and_cold_neutral(monkeypatch):
    from test_krug549 import train_sample
    monkeypatch.setattr(a.old.earlier,'legacy_fit',lambda p,c:None)
    monkeypatch.setattr(a.old.earlier,'controls',lambda q,m:(np.ones(len(q)),np.ones(len(q))*2))
    p=train_sample();cut=pd.Timestamp('2016-01-01')
    model=a.fit(p,cut);q=p.iloc[:3].copy()
    one=a.decide(q,model);two=a.decide(q.drop(columns=['tp','rv']),model)
    for i in range(10):np.testing.assert_array_equal(one[i],two[i])
    model=a.fit(p.iloc[:10],cut);v=a.decide(q,model)
    np.testing.assert_array_equal(v[0],np.full((3,3),2.));assert not v[6].any()
