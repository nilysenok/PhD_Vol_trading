import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue823 as r,queue821 as step,screen823


def test_pair():
    i=np.arange(11)
    x=np.arange(33,dtype=float).reshape(11,3)
    y=i*.1+1.
    s=np.zeros(11,int)
    v=s+22
    a=r.measure(s,v,i,x,y)
    assert (a[1]==a[2]).all()
    np.testing.assert_array_equal(a[-1][:,0],a[-1][:,1])
    s[0]=1
    v[-1]=23
    t=r.measure(s,v,i,x,y)
    assert r.profile(3,t)['pair']==0 and r.profile(3,t)['same']==1
    assert r.profile(3,t)['changed']==1
    assert r.profile(10,t)['changed']==0


def test_scale():
    n=14
    i=np.arange(n)
    v=np.repeat(3,n)
    x=np.ones((n,3))
    y=np.linspace(.5,2,n)
    a=r.measure(v-1,v,i,x,y)
    b=r.measure(v-1,v,i,x,2*y)
    np.testing.assert_allclose(a[-1][:,:2]*2,b[-1][:,:2])
    np.testing.assert_allclose(a[-1][:,2:],b[-1][:,2:])
    assert not a[-1][:,3].any()
    assert not r.measure(v-1,v,i,x,np.ones(n))[-1].any()
    x[1]=.1
    t=r.measure(v-1,v,i,x,y)
    assert r.profile(1,t)['ratio']>1
    assert sum(r.profile(j,t)['remaining'] for j in i)<(x*x).sum()


def test_angular():
    a=np.array([1.,2.,3.])
    assert not r.angle(a,2*a)[2]
    assert r.angle(a,-a)[2] and r.angle(a,a[::-1])[2]
    assert not r.angle(a,a*0)[2]
    assert r.effective(np.zeros((0,3)))==0
    assert r.effective(a[None,:])==pytest.approx(1.)


def test_history():
    empty=np.empty((0,17,25))
    ok=np.empty((0,17),bool)
    s=np.arange(40).astype('datetime64[D]')
    dates=s[:,None]+np.array([1,5,22])
    a=np.random.default_rng(26).uniform(-1,1,(40,25))
    hist=[(s,dates,np.zeros(40,int),a,np.ones((40,3)))]
    for records in [[],hist]:
        result=step.observations(records,s[-1]+23,empty,ok)
        _,table,_,_=step.train(result,0,range(17))
        profiles,counts=r.collect(result,0,range(17),table)
        assert not any(counts.values())
        assert len(profiles)==17
    with pytest.raises(ValueError):
        step.observations(hist,s[-1]+22,empty,ok)
    dates[1,0]=dates[1,1]
    with pytest.raises(ValueError):
        step.observations(hist,s[-1]+23,empty,ok)
