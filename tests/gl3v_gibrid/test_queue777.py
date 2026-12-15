from fractions import Fraction
import numpy as np
from models_v2.gl3v.gibrid import queue777 as r

U=r.U


def sample():
    d=np.datetime64('2015-01-01')+np.arange(80)
    f=np.random.default_rng(42).uniform(.1,2,size=(80,2,4))
    return d,np.ones((80,2)),f


def test_windows():
    d,y,f=sample()
    w,z=r.build(d,['A','B'],y,f,[0,1,2,22,23,43,44])
    assert not w[0].any()
    assert w[1,0,:6].tolist()==[1,1,0,0,0,0]
    assert w[2,0,6:10].tolist()==[1,0,0,1]
    assert w[3,0,6:10].tolist()==[21,0,17,21]
    assert w[4,0,6:10].tolist()==[21,1,18,20]
    assert w[5,0,6:14].tolist()==[21,21,21,0,21,0,17,21]
    assert r.flags(w[-1:]).all()
    assert z[1,0,0]==1
    assert (w[...,2]==w[...,5]).all()


def test_mask():
    d,y,f=sample()
    y[8,1]=np.nan
    y[13,0]=0.
    w,z=r.build(d,['IRAO','B'],y,f,[20,22,43])
    assert w[0,:,1].tolist()==[18,19]
    assert not z[19,0].any() and not z[13,0].any()
    assert z[9,1,0]==8
    assert w[-1,0,9]==0 and w[-1,1,9]==1
    assert w[1,0,2]==19 and w[1,1,2]==20


def test_prefix():
    d,y,f=sample()
    args=['A','B']
    w,z=r.build(d,args,y,f,[60])
    y[60:]=0.
    f[60:]*=19.
    for n in (80,60):
        a,b=r.build(d[:n],args,y[:n],f[:n],[60])
        np.testing.assert_array_equal(w,a)
        np.testing.assert_array_equal(z[:60],b[:60])


def test_exact():
    assert r.row(7,[1.,3.,1.,1.],1.)==[8,U,round(Fraction(U,3)),round(Fraction(U,6)),0,U]
    assert r.rank([])==[0,0,0]
    assert r.rank([[U]*4]*8)==[0,0,0]
    for k in (10**6,10**6+1):
        assert r.rank([[U,U-k,0,0],[U,U+k,0,0]])==[int(k>10**6),0,0]
    assert r.rank([[U,U*a,U*b,U*a*b] for a in (-1,1) for b in (-1,1)])==[1,1,1]
