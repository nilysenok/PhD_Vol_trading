import numpy as np
from models_v2.gl3v.gibrid import queue808 as r


def test_keys():
    x=np.arange(50)
    E,O=r.keys(x).T
    np.testing.assert_array_equal(E,O)
    np.testing.assert_array_equal(E,r.full.keys(x))
    x[0]=r.NA
    E,O=r.keys(x).T
    assert (E<O).all()
    assert r.keys([1]).tolist()==[[r.nearest(r.SCALE**2,50),r.SCALE]]


def test_axis():
    d=np.arange('2014-12-01','2015-02-01',dtype='datetime64[D]')
    x=np.full((len(d),50),r.NA,dtype='i8')
    x[:,12]=1
    x[24,12]=0
    f=r.personal(d,x,d)
    assert f[0,0]==-1 and f[22,1]==2 and f[23,1]==3
    assert f[25,1]==1 and f[26,1]==3
    assert f[d==r.BAD+1,1]==0
    assert not (r.keys(x[0])>f[23,3:5]).any()
    assert not r.signals(f[:,None,:])['Z'].any()
    x[35:]=400
    np.testing.assert_array_equal(r.personal(d,x,d[:36]),f[:36])
    np.testing.assert_array_equal(r.personal(d[:35],x[:35],d[:36]),f[:36])


def test_triple():
    u=np.zeros((1,1,55),dtype='i8')
    u[:,:,1]=3
    u[:,:,3:5]=r.SCALE//10
    u[:,:,5:]=r.NA
    u[0,0,6:9]=[-1,-10,2]
    stat=r.signals(u)
    assert stat['Z']>0 and stat['R']==0 and stat['R0']>0
    u[0,0,6]=r.NA
    stat=r.signals(u)
    assert stat['Z']==0 and stat['R']==0 and stat['R0']==0


def test_phase():
    ok=np.ones((1,10,50),bool)
    ok[0,0,:]=False
    ok[0,0,[1,5,8]]=True
    b=np.zeros_like(ok,float)
    b[0,:,1]=1.
    b[0,:,8]=-1.
    w=np.zeros_like(b)
    w[0,0,1]=1.
    d=np.zeros((1,10),int)
    m,S,D,YS=r.phase(b,w,w,ok,d)
    assert m[0,0] and S[0,0]==1 and D[0,0]==-1 and YS[0,0]==1
    d[0,-1]=2
    assert not r.phase(b,w,w,ok,d)[0][0,0]
    ok[:]=True
    d[:]=0
    assert not r.phase(b[:,:9],w[:,:9],w[:,:9],ok[:,:9],d[:,:9])[0].any()
