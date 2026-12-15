from itertools import combinations
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue783 as r

NAMES=['IRAO']+['B'+str(k) for k in range(16)]


def test_prefix():
    q=np.random.default_rng(42)
    d=np.datetime64('2015-01-01')+np.arange(40)
    y,b,x=q.uniform(.1,2,(3,40,17))
    y[10,1]=np.nan
    w=r.signals(d,NAMES,y,b,x,range(40))
    assert not w[[0,11,20]].any() and np.all(w[21,:,0])
    y[21:]*=9
    b[21:]*=7
    x[22:]*=4
    for n in (21,40):
        z=r.signals(d[:n],NAMES,y[:n],b[:n],x[:n+1],range(22))
        np.testing.assert_array_equal(w[:22],z)


def test_common():
    d=np.arange(4)
    y=np.ones((4,17))*3
    x=y.copy()
    x[1]*=2
    b=np.ones_like(y)
    names=list(range(17))
    assert not r.signals(d,names,y,b,x,[1])[...,1:].any()
    x[1,0]=1.
    y[0,0]=1.
    z=r.signals(d,names,y,b,x,[1])[0]
    assert z[0,1]==-r.U//4
    assert z[0,2]==round(-r.F(5,12)*r.U)
    assert z[0,3]==round(-r.F(5,72)*r.U)
    assert z[0,4]==round(-r.F(5,48)*r.U)


def sample():
    d=np.arange(30)
    t=d+2
    q=np.random.default_rng(11)
    x=q.integers(-r.U,r.U,(30,17,4))
    y=q.integers(1,2*r.U,(30,17))
    return d,t,x,y


def test_pairs():
    d,t,x,y=sample()
    a,b,v=r.graph(d,t)
    assert len(a)==28 and v==27
    w=x[:,:,1]
    direct=sum((w[i].astype(object)-w[j])*(y[i]-y[j]) for i,j in
               combinations(range(len(d)),2) if len({d[i],d[j],t[i],t[j]})==4)
    np.testing.assert_array_equal(direct,r.pair_terms(w,y,a,b))
    for k in 'FDP':
        assert r.fit(w,2*r.U+w,a,b,np.ones(17),k)[3]<0


def test_release():
    old=sample()
    with pytest.raises(ValueError):
        r.prepare([old],31)
    init=r.prepare([],np.datetime64('2015-01-01'))
    active=r.prepare([old],32)
    assert active[2] and not init[2]
    xp=np.ones((2,17))
    z=np.concatenate((xp[:,:,None].astype(int),old[2][:2]),axis=2)
    z[1]=0
    assert all((u==1).all() for u in r.apply(NAMES,init,z,xp)[0].values())
    f,stakes,params=r.apply(NAMES,active,z,xp)
    assert len(f)==17 and len(params)==204
    for key in r.KEYS:
        assert (f[key+'_F'][1]==f['F0'][1]).all()
        assert (f[key+'_N'][1]==1).all()
        assert np.max(np.abs(stakes[key]))<=.5
        a=[row for row in params if row['signal']==key]
        assert a[34]['mu']==a[16]['mu']
