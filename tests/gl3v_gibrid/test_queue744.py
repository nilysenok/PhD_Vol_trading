import numpy as np
from itertools import product
from models_v2.gl3v.gibrid import queue744 as r


def num(s):
    return int(np.datetime64(s,'D').astype(int))


def test_tree():
    s=np.array([num('2016-01-28'),num('2016-01-31'),num('2015-12-29')])
    d=s-np.arange(1,4)
    p=np.array([[.4,.8,0,.4,.7,.2,1,.75],[1,0,0,.8,.2,.3,.2,1],[0,0,0,0,.1,.3,1,1]])
    A={h:r.fixed(s,d,h) for h in (1,2,3,5,7)}
    result,t=r.random_law(s,d,p,A)
    for h in A:
        z=np.zeros_like(A[h])
        tails=np.zeros(3)
        for bits in product([0,1],repeat=p.shape[1]):
            w=np.prod(np.where(bits,p,1-p),axis=1)
            path=np.flatnonzero(bits)+1
            if len(path)<h:
                tails+=w
                z+=A[h]*w[None,:,None]
            else:
                x=np.stack([d,s]+[s+j for j in path])
                z+=np.eye(4)[r.pair(*x[h-1:h+2])]*w[None,:,None]
        np.testing.assert_allclose(z,result[h],rtol=0,atol=2.e-15)
        assert abs(tails.max()-t[h])<1.e-14


def test_future():
    cut=num('2015-01-01')
    s=np.array([cut+100])
    a=np.arange(cut-120,s[0]+50)
    for axis in (a[a<s[0]],np.r_[a[a<s[0]],s[0]+50]):
        first=r.issue([a,a[::2]],s,cut)[0]
        other=r.issue([axis,axis[axis%2==a[0]%2]],s,cut)[0]
        for h in r.H:
            np.testing.assert_array_equal(first[h],other[h])
            assert first[h].shape==(3,5,1,2,4)


def test_timing():
    s=np.array([num('2016-01-01')])
    assert np.array_equal(r.flags(s-3,s)[:,0],[1,1,1])
    assert r.fixed(s,s-3,1)[2,0,2]==1
    x=s[0]+np.array([-2,0,5,6,9,10,13])
    for h in (1,5):
        ok,v,c=r.dates(s,x,h)
        assert ok[0] and v[0]==x[1+h]
        assert not r.dates(s,x[x!=s[0]],h)[0][0]


def test_empty():
    s=np.arange(100,109)
    d=r.previous(s,np.array([],dtype=int))
    np.testing.assert_array_equal(d,s-1)
    A=r.fixed(s,d,5)
    assert r.empirical(s[:3],s,d,5,A) is A
    law=r.empirical(np.arange(0,100),s,d,5,A)
    assert np.all(law[0,:,0]==1)
