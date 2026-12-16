import numpy as np
from models_v2.gl3v.gibrid import queue807 as r


def test_axis():
    assert [r.nearest(i,4) for i in [1,9,25]]==[0,2,2]
    d=np.arange('2014-12-01','2015-02-01',dtype='datetime64[D]')
    x=np.ones((len(d),50),dtype='i8')
    x[24,2]=r.NA
    x[25]=0
    f=r.personal(d,x,d)
    assert f[0,0]==-1 and f[22,1]==2 and f[23,1]==3
    assert f[25,1]==0 and f[26,1]==1 and f[27,1]==3
    assert f[d==r.BAD+1,1]==0
    assert not (r.keys(x[0])>f[23,2]).any()
    x[35:]=400
    np.testing.assert_array_equal(r.personal(d,x,d[:36]),f[:36])
    np.testing.assert_array_equal(r.personal(d[:35],x[:35],d[:36]),f[:36])


def test_table():
    p=np.array([.36,.16,.09,.09,.09,.09,.09,.03])
    T=p>.1
    N=np.zeros_like(p,dtype=bool)
    N[0]=1
    a=r.marginals(p,N,T)
    N[:]=0
    N[2:6]=1
    b=r.marginals(p,N,T)
    np.testing.assert_allclose(a[:2],b[:2])
    assert a[3]>0>b[3]


def test_phase():
    u=np.zeros((1,10,54),dtype='i8')
    u[:,:,1]=3
    u[:,:,2]=r.SCALE//2
    u[:,:,4:]=1
    u[:,:,5:8]=[-1,-10,2]
    n,a=r.signals(u)
    assert (n==9).all() and (a['S']>a['D']).all() and (a['R']>0).all()
    z=u.copy()
    z[:,:,4:]=z[:,:,4:].reshape(1,10,5,10)[:,:,:,::-1].reshape(1,10,50).copy()
    np.testing.assert_allclose(r.signals(z)[1]['R'],-a['R'])
    u[0,1:,4:]=1
    assert r.signals(u)[1]['S'][0,0]==0
    u[0,-1,0]=1
    n,s=r.signals(u)
    assert n[0,0]==8 and n[0,-1]==0 and not s['S'].any()
