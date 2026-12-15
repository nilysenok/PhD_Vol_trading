import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue791 as r


def test_hull():
    k=np.eye(2)
    for a in ([[1,2],[-1,-1],[0,-1]],[[0,0]],[[1,1],[-1,-1]]):
        np.testing.assert_array_equal(r.free(np.array(a,dtype=float),k),np.zeros(2))
    t=r.free(np.array([[-1.,2.],[1.,2.],[1.,3.],[1.,3.]]),k)
    np.testing.assert_allclose(t,[0,1])
    t=r.free(np.array([[100.,0.]]),k)
    np.testing.assert_allclose(t,[np.sqrt(5.5),0])
    np.testing.assert_array_equal(r.straight(np.array([[1.,4.],[-1.,2.]]),k,[1.,0.]),[0.,0.])


def test_masks():
    n=123
    d=np.datetime64('2015-03-01')+np.arange(n)
    days=d[:,None]+np.r_[-np.arange(23),23]
    ix=np.unique(days,return_inverse=True)[1].reshape(days.shape)
    vals=np.stack([np.arange(n),np.arange(n)**2],axis=1)
    actual=r.reductions(vals,ix)
    expected=[vals.sum(0)]+[vals[(days!=a).all(axis=1)].sum(0) for a in np.unique(days)]
    np.testing.assert_array_equal(actual,expected)
    z=np.stack([np.arange(n)/n,np.sin(np.arange(n))*.2],axis=1)
    rho=1.5-z[:,0]
    w=dict(Z=0,H=.5,V=.1,D=0,M=.1)
    mean,all_steps=r.estimate(z,days,rho,w)
    for a,b in [('D','Z'),('M','V')]:
        np.testing.assert_array_equal(all_steps[a][0],all_steps[b][0])
    assert all_steps['U'][2]>0
    for key,(t,m,q,g,budget) in all_steps.items():
        b=np.einsum('ij,j->i',z-mean,t)
        gains=np.log1p(b)-rho*b
        masks=[np.ones(n,bool)]
        if not key.endswith('F'):
            masks.extend((days!=a).all(axis=1) for a in np.unique(days))
        assert m==len(masks) and g>=q
        assert abs(min(gains[a].sum() for a in masks)-g)<1.e-12
    _,constant=r.estimate(np.zeros_like(z),days,rho,w)
    assert all(not t.any() for t,*_ in constant.values())


def test_query():
    d=np.datetime64('2016-01-01')+np.arange(35)
    z=np.zeros((len(d),4),dtype='i8')
    z[22:,0]=1
    z[25]=0
    z[26,2:]=[100,50]
    for j in [0,22,23,26,27]:
        s=d[[j]]
        first=r.query(d,z,s)
        alt=z.copy()
        alt[j:]=100
        for other in (r.query(d[:j],z[:j],s),r.query(d,alt,s)):
            for a,b in zip(first,other):
                np.testing.assert_array_equal(a,b)
        assert bool(first[0][0,0])==(j in (23,27))
    xp=np.ones((2,17))
    inp=np.zeros((2,17,4),dtype='i8')
    inp[0,:,0]=1
    weights=[dict(Z=0.,H=.5,D=0.,M=.1,V=.1)]*17
    days=np.datetime64('2015-03-01')+np.arange(80)[:,None]+np.r_[-np.arange(23),1]
    z=np.stack([np.arange(80)/80,np.zeros(80)],1)
    state=(np.zeros(80),z,days,1.5-z[:,0])
    f,stakes,_=r.apply(state,inp,xp,list(range(17)),weights)
    assert f['Z'][0,0]!=1. and f['Z'][1,0]==1.
    np.testing.assert_array_equal(f['Z'],f['U'])


def test_maturity():
    old=np.datetime64('2016-01-01')+np.arange(80)
    history=[(old,old+22,np.arange(80)%17)]
    with pytest.raises(ValueError):
        r.eligible(history,old[-1]+22)
