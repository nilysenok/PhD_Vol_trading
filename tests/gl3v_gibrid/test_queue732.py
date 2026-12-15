from itertools import product,permutations
import numpy as np
from models_v2.gl3v.gibrid import queue732 as g


def test_noise():
    levels=np.array(list(product([-1.,1.],repeat=6)))
    shock=np.diff(levels,axis=1)[:,[0,1,3,4]]
    N,n,l,_=g.pairing(shock)
    assert N.mean()==1 and abs(n).max()<=1 and l.mean()==0
    direct=g.pairing(g.SIGNS)
    assert direct[0].mean()==0
    keep=(g.SIGNS[:,0]!=g.SIGNS[:,1])&(g.SIGNS[:,2]!=g.SIGNS[:,3])
    assert (direct[0][keep]==1).all() and (direct[1][keep]==.5).all()
    assert direct[1].min()==-1
    assert g.pairing(np.array([[.2,-.2,.3,-.3]]))[0][0]>0
    perm=np.array(list(permutations([1.,2.,-3.,5.])))
    assert abs(g.pairing(perm)[1].mean())<1.e-14


def test_sign_baseline():
    a,b=np.array([.3,.2,0.,.5]),np.array([.1,.6,.4,.7])
    pairs=np.array(list(product(g.SIGNS*a,g.SIGNS*b)))
    _,_,_,_,pos,bg,neg,soft=g.moments(pairs)
    for x in [pos-bg,neg,soft]:
        assert abs(np.prod(x,1).mean())<1.e-14
    np.testing.assert_allclose(np.prod(pos,1).mean(),np.prod(bg,1).mean(),atol=1.e-14)


def test_empty():
    c=np.ones((2,17,51))
    c[0,8:]=np.nan
    s,code,x,_=g.windows(c)
    assert (s[0,:,2]==0).all() and not code[0].any()
    assert (s[1,:,2]==40).all() and (s[1,:,3:5]==80).all() and not x.any()
    c[1,2,12]=np.nan
    s,code,*_=g.windows(c)
    assert s[1,2,1]==28 and code[1,0,1]==(2**17-1-1-4)


def test_common_and_cut():
    rng=np.random.default_rng(42)
    c=np.exp(rng.normal(size=(6,17,51)))
    c[1]=c[1,0]
    idx=np.broadcast_to(np.array([-1,0,1,2])[:,None],(4,17))
    actual=g.snapshot(c,idx)
    assert abs(actual[2][2,:,8]).max()<1.e-13
    np.testing.assert_allclose(actual[2][:,:,8],actual[2][:,:,9]-actual[2][:,:,10],atol=1.e-13)
    c[3:]=1.
    for later in (c,c[:3]):
        for a,b in zip(actual,g.snapshot(later,idx)):
            np.testing.assert_array_equal(a,b)
