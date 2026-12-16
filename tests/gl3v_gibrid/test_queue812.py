import numpy as np
from itertools import product
from models_v2.gl3v.gibrid import queue812 as r


def make(m=10):
    f=np.zeros((1,m,49,4),dtype='<i8')
    f[:,:,:,1]=3
    return f


def test_a():
    f=make()
    f[0,0,[0,3],2]=[1,-1]
    f[0,1,[0,3],2]=[1,-1]
    x=r.measure(f)[0,0,0]
    assert list(x[:8])==[8,72,2,1,1,1,1,1]
    f[0,1,:,2]*=-1
    assert list(r.measure(f)[0,0,0,:8])==[8,72,2,1,1,0,1,-1]


def test_lag():
    f=make()
    f[0,0,[3,6],2]=[1,1]
    f[0,1,[0,9],2]=[1,-1]
    assert list(r.measure(f)[0,0,0,8:14])==[2,1,1,1,1,1]
    f[0,1,:,2]*=-1
    assert list(r.measure(f)[0,0,0,8:14])==[2,1,1,0,1,-1]


def test_identity():
    z=np.array([[[a,b],[-a,-b]] for a,b in product([1,-1],repeat=2)])
    assert not z.sum(1).any()
    e,rep,k=r.identity(z)
    assert set(e)=={16} and set(rep)=={2}
    assert k.tolist()==[16,-16,-16,16] and k.sum()==0
    z[:,:,1]=0
    assert not r.identity(z)[2].any()


def test_mask():
    f=make()
    f[0,1,:,0]=1
    assert not r.measure(f).any()
    assert not r.measure(make(9)).any()
    f=make()
    f[0,:,48,2]=1
    f[0,0,0,2]=1
    assert not r.measure(f)[:,:,:,2:].any()
    f[0,0,1,1]=0
    assert list(r.measure(f)[0,0,:,0])==[8,7,8]


def test_cut():
    f=np.repeat(make(),4,axis=0)
    f[:,:4,:,2]=1
    first=r.measure(f)[:2]
    assert not first[:,:,:,6:8].any()
    f[2:,:,:,1]=0
    np.testing.assert_array_equal(r.measure(f)[:2],first)
    np.testing.assert_array_equal(r.measure(f[:2]),first)
