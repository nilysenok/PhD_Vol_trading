import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue817 as r,queue816 as prev


def test_repeated():
    x=np.arange(7.)-3.
    a=np.stack([x,x],axis=1)
    w=np.exp(x)
    g,part,q=r.project(x,a,w)
    assert g>0 and abs(part)<1.e-12 and q<1.e-25
    v=x*x
    v-=np.mean(v)
    _,_,q=r.project(v,a,np.ones_like(x))
    assert q==pytest.approx(np.sum(v*v))


def test_zero():
    x=np.zeros(4)
    t,h=r.training(np.arange(4),x,x[:,None],np.ones(4),0.,0.)
    assert t['shrink0']==t['shrink1']==1
    assert t['eff']==t['share']==t['fresh']==0.
    with pytest.raises(AssertionError):
        r.training(np.arange(4),x,x[:,None],np.ones(4),1.,0.)


def test_modes():
    v=np.eye(17)*44-np.full((17,17),22/17)
    np.testing.assert_allclose(np.linalg.eigvalsh(v),[22]+[44]*16)
    np.testing.assert_allclose(v.diagonal(),44-22/17)
    x=np.array([-1.,1.])
    gamma=.01
    for mean in (gamma,0.):
        w=np.exp(x*gamma)*(1+x*(44*gamma-22*mean)/2)
        stats,_=r.training(np.arange(2),x,x[:,None],w,gamma,mean)
        assert stats['H1']==pytest.approx(2.)


def test_concentration():
    assert r.concentration(np.array([1,1,2]),np.array([3.,4.,0.]))=={'eff':1.,'share':1.}
    assert r.concentration(np.array([1,1,2]),np.array([3.,4.,7.]))=={'eff':2.,'share':.5}


def test_cross():
    b=np.ones(8)
    x=np.array([1.,2.,2.,2.,2.,2.,2.,2.])
    h=r.boundary(b,x)
    f=np.array([1.,2.,1.,1.,h[4],2.,1.,1.])
    new=np.array([2.,h[1],h[2],2.,1.,1.,1.,.5])
    old=prev.menu(b,x,f)
    out=prev.menu(b,x,new)
    a=r.outcome(x,b,x,f,new,old,out)
    assert [a[k] for k in ('equal','tie','still','away','toward','hit','toB','toX')]==[1,1,1,1,4,4,2,2]
    assert a['positive']==pytest.approx(a['harm'])
    assert a['positive']>0


def test_maturity():
    i=np.repeat(np.arange(17),31)
    s=np.tile(np.arange(31),17).astype('datetime64[D]')
    z=np.random.default_rng(42).normal(size=(len(s),16))
    y=np.ones((len(s),4))
    cut=np.datetime64('1970-01-30')
    mask=s+1<cut
    def past():
        return prev.eligible([(s[mask],s[mask]+1,i[mask],z[mask],y[mask])],cut)[2]
    a=past()
    y[~mask]*=100
    z[~mask]*=40
    for v,w in zip(a,past()):
        np.testing.assert_array_equal(v,w)
    with pytest.raises(ValueError):
        prev.eligible([(s,s+1,i,z,y)],cut)
