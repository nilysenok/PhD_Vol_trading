import numpy as np
from itertools import product
from models_v2.gl3v.gibrid import queue745 as r


def test_expect():
    p=np.array([[.2,0,.8,1,.6],[.6,.6,.4,.3,0]])
    s=np.array([16799,17166])
    for h in (1,2,4):
        alt=r.control(s+4)-r.control(s)
        a=r.base_expectation(s,p,h,alt)
        e=np.zeros_like(a)
        for bits in product([0,1],repeat=p.shape[1]):
            w=np.prod(np.where(bits,p,1-p),axis=1)
            q=[s]+[s+j+1 for j,t in enumerate(bits) if t]
            b=alt if len(q)<=h else r.control(q[h])-r.control(q[h-1])
            e+=w[:,None]*b
        np.testing.assert_allclose(a,e,atol=2.e-15,rtol=0.)


def test_cut():
    s=np.array([16100])
    a=np.arange(15900,16200)
    x=r.expected([a,a[::3]],s,16050)
    for d in (a[a<s[0]],np.r_[a[a<s[0]],16121]):
        y=r.expected([d,d[::3]],s,16050)
        for h in x:
            np.testing.assert_array_equal(x[h],y[h])


def test_singular():
    s=np.arange(32)
    i=np.arange(32)%2
    x=np.ones((32,12))
    y=np.ones(32)
    b,g,t,u,v=r.coefficients(s,i,x,y)
    assert max(t)<1.e-12 and not v.any()
    x[:,:9]=0
    y[i==1]*=-1
    _,_,t,u,v=r.coefficients(s,i,x,y)
    assert np.all(t==32) and not u.any()
    np.testing.assert_allclose(v[0],-v[1])
    assert not v[2:].any()
    assert not r.coefficients(s[:0],i[:0],x[:0],y[:0])[-1].any()


def test_gain():
    p=np.array([.01,.5])
    pair,d,n=r.g.distribute(p,np.array([2.,-.8]))
    ref,c,_=r.g.distribute(p,np.array([0.,.1]))
    assert n==2
    r.extra(np.arange(2),np.arange(2)+1,np.eye(2),pair,d,ref,c)
