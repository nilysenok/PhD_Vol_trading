import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue769 as r


def test_features():
    z=np.zeros((3,17,53),dtype=np.int64)
    z[...,10:18]=1
    z[...,20:28]=2
    z[...,18]=z[...,28]=1
    z[:,1,18]=0
    z[0,0,51]=150000000
    z[1,0,51]=-50000000
    f=r.features(z)
    assert not f[:,1].any()
    assert f[0,0].tolist()==[1]+[5000]*3+[2500]*3+[5000]*3+[2500]*3+[2]
    assert f[1,0,-1]==0
    z[2]=0
    assert np.array_equal(f[:2],r.features(z[:2]))
    assert np.array_equal(f[:2],r.features(z)[:2])


def test_weights():
    x=np.zeros((3,14),int)
    x[:,0]=1
    x[1,-1]=5000
    w,changed,tv=r.neighbours(x,x[:1])
    assert changed[0] and 0<tv[0]<1
    np.testing.assert_allclose(w[0],1/3)
    np.testing.assert_allclose(w[1][0],[13.5/28,1/28,13.5/28])
    x[:,1:13]=10000
    x[1,-1]=0
    w,changed,tv=r.neighbours(x,x)
    assert not changed.any() and not tv.any()
    np.testing.assert_allclose(w[0],w[1])


def test_maturity_and_donors():
    names=['IRAO']+['B'+str(j) for j in range(16)]
    s=np.array(['2015-01-19','2015-01-21'],dtype='datetime64[D]')
    y=np.ones((2,17))
    y[:,11:]=0
    v=np.tile((s+1)[:,None],(1,17))
    v[1,10]+=1
    z=np.zeros((2,17,53),np.int64)
    x=np.ones((2,17,14),np.int64)
    cut=s[-1]+3
    a=r.sample(names,s,y,v,z,x,cut)
    assert a[4].tolist()==[9]*20+[0]
    assert a[5].tolist()==[9]*10+[10]*11
    with pytest.raises(ValueError):
        r.sample(names,s,y,v,z,x,cut-1)
    with pytest.raises(ValueError):
        r.by_name([a],cut-1)
    t=r.by_name([a],cut)
    assert r.profile(t[0],x[:,0],y[:,0])[0]['actions']==0
    assert r.profile(t[1],x[:,1],y[:,1])[0]['actions']==2
    assert r.profile(t[10],x[:,10],y[:,10])[0]['n']==1
    before=r.by_name([r.sample(names,s[:1],y[:1],v[:1],z[:1],x[:1],s[1])],s[1])[1]
    y[1]*=17
    x[1]*=13
    again=r.by_name([r.sample(names,s[:1],y[:1],v[:1],z[:1],x[:1],s[1])],s[1])[1]
    for b,f in zip(before,again):
        np.testing.assert_array_equal(b,f)
