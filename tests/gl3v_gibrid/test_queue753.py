from itertools import product
import numpy as np
from models_v2.gl3v.gibrid import queue753 as f


def tags(*days):
    return f.flags(np.array(days,dtype='datetime64[D]').astype(int)).astype(int).tolist()


def test_shift():
    assert tags('2015-07-02','2015-07-03','2015-07-04','2015-07-06')==[
        [1,0,0],[0,1,0],[0,0,0],[0,0,1]]
    assert tags('2017-01-02','2017-01-03')==[[0,1,0],[0,0,1]]


def test_year():
    assert tags('2010-12-31')==[[0,1,0]]
    assert tags('2016-12-30')==[[1,0,0]]
    assert tags('2014-11-27','2014-11-28')==[[0,1,0],[0,0,1]]


def test_tree():
    p=np.array([[.2,0.,.5,.4],[0.,1.,0.,1.]])
    laws=f.spread(p,(1,2,3))
    for h,(prob,tail) in laws.items():
        check=np.zeros((2,5))
        for b in product((0,1),repeat=4):
            i=np.flatnonzero(b)
            check[:,i[h-1] if len(i)>=h else 4]+=np.where(b,p,1-p).prod(1)
        np.testing.assert_allclose(np.c_[prob,tail],check,atol=1.e-15,rtol=0.)


def test_cut():
    old=[np.arange(16000,16100) for _ in range(17)]
    new=[np.arange(16000,16300) for _ in range(17)]
    future=[np.r_[a,np.arange(16101,16300,2)] for a in old]
    s=np.arange(16100,16104)
    for a,b,c in zip(*(f.design(x,s,16100) for x in (old,new,future))):
        for j in (1,2,3):
            np.testing.assert_array_equal(a[j],b[j])
            np.testing.assert_array_equal(a[j],c[j])
        assert (a[2][:,0]==a[2][:,1]).all()


def test_rank():
    gen=np.random.default_rng(753)
    x=gen.normal(size=(5,17,39))
    z=gen.normal(size=(5,17,3))
    z[:,:,1]=x[:,:,0]
    state=list(f.geometry(x,z))
    assert state[1]==(41,41,0.) and state[0][1]==40
