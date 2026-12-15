from itertools import combinations
import numpy as np
from models_v2.gl3v.gibrid import queue784 as r


def sample():
    q=np.random.default_rng(42)
    x=q.uniform(-1,1,(14,17))
    y=q.uniform(.1,2,(14,17))
    return x,y,np.arange(10),np.arange(4,14)


def direct(x,y,w):
    m=(22+w@y)/(22+w.sum())
    z=y/m
    edges=[(j,k) for j,k in combinations(range(len(x)),2) if k-j!=4]
    mass=sum(w[j]*w[k] for j,k in edges)
    H=np.zeros((17,17))
    g=np.zeros(17)
    for j,k in edges:
        d=np.diag(x[j]-x[k])
        a=w.sum()*w[j]*w[k]/(2*mass)
        H+=a*np.einsum('ij,jk,kl->il',d,r.P,d)
        g+=a*(d@(r.P@(z[j]-z[k])))
    return r.solve(H,g)[0]


def test_influence():
    x,y,a,b=sample()
    m=(22+y.sum(0))/(22+len(y))
    H,g,d,e,du=r.influence(x,y,m,a,b)
    w=np.ones(len(y))
    np.testing.assert_allclose(d,direct(x,y,w),atol=1.e-13)
    for i,j in [(0,2),(4,9)]:
        h=1.e-5
        v=w*0
        v[i]=h
        v[j]=-h
        dv=(direct(x,y,w+v)-direct(x,y,w-v))/(2*h)
        np.testing.assert_allclose(du[i]-du[j],dv,atol=1.e-10)


def test_same():
    x,y,a,b=sample()
    z=2.+np.arange(len(x))[:,None]-.7*x
    H,g,delta,_,_=r.influence(x,z,np.ones(17),a,b)
    np.testing.assert_allclose(.7*H@r.ONE,-g,atol=1.e-12)
    np.testing.assert_allclose(delta,0.,atol=1.e-12)
    m=np.ones(17)
    stats,d,v=r.coefficients(x*0,y,m,a,b,np.arange(len(y)),1)
    assert not any(stats.values()) and not d.any() and not v.any()


def test_kernel():
    x,y,a,b=sample()
    t=np.arange(len(y))
    t[6:]+=5
    k=np.maximum(0,1-np.abs(t-t[:,None])/7)
    v=x-x.mean(0)
    np.testing.assert_allclose(r.covariance(x,t,5),np.einsum('ij,ik,kl->jl',v,k,v),atol=1.e-13)
    stats,d,v=r.coefficients(x,y,np.ones(17),a,b,t,5)
    assert 0<=stats['rho']<=1 and 0<=stats['q']<=1
    assert r.bound(.25,d)==0
    assert r.bound(0.,np.array([.5,-1.]))==.25
    H=r.system(x,y,a,b)[0]
    assert abs(d@H@d-v@H@v)<1.e-12
    assert abs((H@r.ONE)@v)<1.e-12


def test_derivative():
    y=np.ones((4,17))
    t=np.arange(4)[:,None]+np.zeros_like(y)
    a=.1*y
    b=-.1*y
    e=r.price(y,t,2*y,a,b)
    assert e['slope']<0 and e['gain']<0
    init=r.prior.prepare([],np.datetime64('2015-01-01'))
    x,_,_,_=r.apply(list(range(17)),init,np.zeros((4,17,5)),y,np.array([],int),1)
    assert len(x)==30 and all(np.array_equal(w,y) for w in x.values())
