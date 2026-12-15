import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue788 as r


def test_access_and_age():
    d=np.arange(9)
    z=np.ones((9,17,27),dtype='i8')
    z[:,:,24]=np.arange(9)[:,None]*10**7
    z[4,0,24]=10**9
    y=np.ones((9,17))
    s=np.array([5])
    b=y[[0]]
    def run():
        return r.feature(d,z,y,s,b)
    a=run()
    assert a[0,0,0]==1 and a[0,0,47]==1
    assert abs(a[0,0,49]-.01)<1.e-12
    np.testing.assert_array_equal(a,r.feature(d[:5],z[:5],y[:5],s,b))
    z[5:]=0
    y[5:]=1.e3
    np.testing.assert_array_equal(a,run())
    z[2,1:8,0]=0
    assert run()[0,0,0]==1
    z[2,8,0]=0
    assert not run()[0,0].any()
    z[4,-1,0]=0
    assert not run()[0,0].any()
    assert not r.feature(d,z,y,np.array([2]),b).any()


def test_scaling_and_cold():
    rng=np.random.default_rng(42)
    f=rng.normal(size=(80,67))
    f[:,46]=f[:,47]
    f[:,48]=1.
    z=r.standardize(f,f,np.ones(80))
    np.testing.assert_allclose(z[4][:,0],z[4][:,1],atol=1.e-13)
    assert not z[4][:,2].any()
    f[:,46]*=7
    w=r.standardize(f,f,np.ones(80))
    np.testing.assert_allclose(z[4],w[4],atol=1.e-13)
    a=np.ones((2,17,68))
    y=np.ones((2,17))
    prices,_,_=r.apply(None,a,y,list('abcdefghijklmnopq'))
    assert len(prices)==25 and all(np.array_equal(v,y) for v in prices.values())


def test_feedback_and_bounds():
    x=np.ones((8,2))
    t=r.solve(x,np.zeros(8),np.ones(8),np.zeros(2))
    assert (t==r.CAP).all()
    u=r.solve(x,np.ones(8)*3,np.ones(8),np.zeros(2))
    assert (u==-r.CAP).all()
    assert not r.solve(x,np.ones(8),np.ones(8),np.zeros(2)).any()
    d=np.arange('2015-01-01','2015-01-24',dtype='datetime64[D]')
    dates=np.repeat(d,17)
    labels=dates+1
    i=np.tile(np.arange(17),len(d))
    raw=np.random.default_rng(7).normal(size=(len(dates),67))
    history=[(dates,labels,i,raw,np.ones(len(dates)))]
    held=np.ones((1,17,68))
    with pytest.raises(ValueError):
        r.prepare(history,d[-1]+1,held)
    _,state,count=r.prepare(history,d[-1]+2,held)
    assert count==21
    pred,_,_=r.apply(state,held,np.ones((1,17)),list('abcdefghijklmnopq'))
    assert all(abs(v-1).max()<1.e-11 for v in pred.values())
