import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue801 as r


def fixture():
    return np.exp(np.random.default_rng(801).normal(size=(30,17,4)))


def test_symmetry():
    for h in r.H:
        p=fixture()
        d,prices,_,_=r.actions(p,h)
        b=p[:,:,0]
        x=p[:,:,1+r.H.index(h)]
        np.testing.assert_array_equal(d[:,:,:,1],-d[:,:,:,0])
        assert abs(prices[:,:,:,0].sum(1)).max()<1.e-13
        assert abs(d*np.maximum(x,b)[:,:,None,None]).max()<=.5
        assert all(g['active'] for g in r.support(np.maximum(x,b),(d,prices,np.zeros(5),np.zeros(5))))


def test_equal_near_and_extreme():
    p=np.ones((4,17,4))
    p[1,:,1]=3
    p[2:,0,1]=[1.e-12,1.e12]
    p[2:,1,1]=[np.nextafter(1.,2.),np.nextafter(1.,0.)]
    d=r.actions(p,1)[0]
    assert (d[0]==0).all() and abs(d[1,:,:,0]).max()<1.e-15
    assert (abs(d[2:,1])<1.e-15).all()
    assert abs(d[2:,0]).max()<=.5
    with pytest.raises(ValueError):
        r.actions(p[:,:16],1)
    p[1,2,1]=np.nan
    with pytest.raises(ValueError):
        r.actions(p,1)


def test_clock():
    for h in r.H:
        p=fixture()
        before=r.actions(p,h)[0][:11]
        p[11:]=1.
        np.testing.assert_array_equal(before,r.actions(p,h)[0][:11])
        np.testing.assert_array_equal(before,r.actions(p[:11].copy(),h)[0])
        np.testing.assert_allclose(before[:,::-1],r.actions(p[:11,::-1],h)[0],atol=1.e-13)


def test_m17():
    p=fixture()
    B,X,Y=p[:,:,0],p[:,:,2],np.random.default_rng(42).lognormal(size=(30,17))
    Y[:10,0]=0
    Y[0,1:6]=0
    d,H,_,_=r.actions(p,5)
    d=d[:,:,0,0]
    row=r.moments(Y,B,X,d,H[:,:,0,0])
    assert abs(row['all_h'])<1.e-14
    assert abs(row['valid_h']-row['weight_h'])>1.e-9
    for name,f in [('B',B),('X',X)]:
        for sign in [1,-1]:
            g=f/(1+sign*f*d)
            gain=np.log(f/g)+Y*(1/f-1/g)
            obs=np.mean(np.where(Y>0,gain,0).sum(0)/(Y>0).sum(0))
            assert abs(obs-sign*row['odd_'+name]+row['cost_'+name])<1.e-13


def test_controls():
    p=fixture()
    p[:,:,0]=1.
    p[:,8,1]=1.
    p[:,9:,1]=1/p[:,:8,1]
    d=r.actions(p,1)[0]
    np.testing.assert_allclose(d[:,:,1],d[:,:,2],atol=1.e-15)
    p[:,:,3]=p[:,:,1]
    assert (r.actions(p,5)[0][:,:,3]==0).all()
