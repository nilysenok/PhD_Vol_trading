import numpy as np
from models_v2.gl3v.gibrid import queue778 as r,queue777 as clock

U=r.U


def sample():
    d=np.datetime64('2015-03-01')+np.arange(100)
    y=np.ones((100,17))
    f=np.ones((100,17,4))
    return d,y,f


def calc(d,y,f,t):
    rows=np.stack([clock.receipts(d,str(i),y[:,i],f[:,i])[2] for i in range(17)],axis=1)
    w=r.windows(y,rows,t)
    z=r.measures(rows)
    return w,r.summary(w,z),z


def test_impulse():
    d,y,f=sample()
    y[45]=2.
    w,x,z=calc(d,y,f,range(46,88))
    assert np.array_equal(x[:21,...,0],-x[21:,...,0])
    assert not x[:,:,[1,2,4,5]].any()
    assert np.array_equal(x[:,:,0],x[:,:,3])
    assert x[0,0,0,0]==21*16*U
    row=next(r.profile(w,x,['A']))
    assert row['pos']==row['neg']==21 and row['half']==42
    assert row['stablepos']==row['stableneg']==0
    assert abs(row['absolute']-2.)<1.e-14
    assert r.block(w)['maximum']==42


def test_rounding():
    assert r.errors([1,U,2*U,-U,U,U//2+1])==(1-U//2,2,-1,1)
    assert r.errors([1,U,U,-U//2,U//2,U+3])==(3,3,-2,2)
    assert r.errors([1,U,U,-U//2,U//2,U+1])==(1,1,0,0)


def test_cut():
    d,y,f=sample()
    y[24,3]=np.nan
    y[33,4]=0
    y[43,1]=4.
    f[42,1]=[1.,2.,.5,1.]
    w,x,z=calc(d,y,f,[0,20,58])
    assert not x[:2].any()
    assert not np.isin([25,34],w[2]).any()
    assert z[43,1,2]<0 and z[43,1,5]>0
    f[58:]=7.
    y[58:]=2.
    for n in (58,100):
        a,b,_=calc(d[:n],y[:n],f[:n],[58])
        np.testing.assert_array_equal(w[-1:],a)
        np.testing.assert_array_equal(x[-1:],b)


def test_flat():
    d,y,f=sample()
    w,x,z=calc(d,2*y,f,[43,44,45])
    assert (z[1:,:,0]==16*U).all()
    assert not x[...,0].any()
    assert not z[:,:,1:3].any()
    assert r.block(w)['both']==3
    assert r.block(w[:0])['net']==0.
