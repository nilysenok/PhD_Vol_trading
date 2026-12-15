import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue747 as r


def test_cycle():
    x=np.arange(3)[:,None,None]*r.D
    node,p=r.project(x)
    np.testing.assert_allclose(x,p,atol=2.e-15)
    assert r.energy(x,p)['lower']>.99999999
    np.testing.assert_allclose(node.sum(1),0.,atol=3.e-15)
    x[:]=0
    x[:,[0,16]]=1
    x[:,1]=-1
    assert not r.project(x)[1].any()
    assert r.energy(x,r.project(x)[1])['upper']==0
    assert r.ranks(np.zeros((50,50)))==(0,0,0,0)
    assert len(r.span(np.diag([1.e-12,1.,2.]))[0])==2


def test_receiver():
    x=np.random.default_rng(42).uniform(-1,1,(4,17))
    z=r.state(x)[0]
    own=x.copy()
    own[:,0]=0
    own[:,1]=.9
    np.testing.assert_array_equal(z[:,:,0],r.state(own)[0][:,:,0])
    x[:,2:]=x[:,2:][:,::-1]
    np.testing.assert_allclose(z[:,:,0],r.state(x)[0][:,:,0],atol=1.e-14)
    assert r.state(np.zeros_like(x))[2]==4*136


def test_missing():
    names=['IRAO']+['B'+str(k) for k in range(16)]
    s=np.array(['2015-01-19','2015-01-20'],dtype='datetime64[D]')
    y=np.ones((2,17))
    v=np.tile((s+1)[:,None],(1,17))
    v[1,2]+=1
    both,same,_=r.mask(names,s,y,v,s[-1]+2)
    assert both.sum()==256 and same.sum()==240
    with pytest.raises(ValueError):
        r.mask(names,s,y,v,s[-1]+1)


def test_cut():
    x=np.random.default_rng(12).uniform(-1,1,(35,17))
    def run(x):
        a=r.History()
        z,w,n=r.state(x[:25])
        v=np.tile(np.arange(25)[:,None]+1,(1,136))
        t=v>0
        a.append(np.arange(25),t,t,v,x[:25],z,w,25)
        o={'geometry':[],'pairs':[],'names':[]}
        u,_,n=r.state(x[25:26])
        a.report(26,list(range(17)),{},u,n,o)
        with pytest.raises(ValueError):
            a.report(25,list(range(17)),{},u,n,o)
        return o
    base=run(x)
    x[26:]=0
    assert run(x)==run(x[:26])==base
