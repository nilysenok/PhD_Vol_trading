import itertools
import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue670 as q


def test_frozen():
    f=np.tile(np.arange(1.,18.),(3,1))
    n=np.ones_like(f)
    t,r=q.bridges(f,f,f*4,n)
    assert not r.any() and t[0,0,2]==9.5 and t[0,0,1]==2.
    f[0,0]=200.
    n[-1,:9]=-1.
    v,r=q.bridges(f,f,4*f,n)
    assert v[0,0,2]==9.5 and r.sum()==8
    for i in range(17):
        assert (v[-1,i,2]==f[-1,i])
    for i in range(9):
        assert (v[-1,i]==f[-1,i]).all()
    with pytest.raises(ValueError):
        q.bridges(f,None,4*f,n)


def test_cut():
    rng=np.random.default_rng(42)
    data=[rng.uniform(.01,2,(19,17)) for _ in range(4)]
    T,r=q.bridges(*data)
    for x in data:
        x[7:]*=10.
    for stop in (7,19):
        u,v=q.bridges(*(x[:stop] for x in data))
        np.testing.assert_array_equal(u[:7],T[:7])
        np.testing.assert_array_equal(v[:7],r[:7])
    y=data[0].copy()
    f,g=data[1:3]
    before=q.parts(y,f,g,T)[0]
    y[8:]*=2.
    assert np.array_equal(before[:8],q.parts(y,f,g,T)[0][:8])
    y[8:]=np.nan
    np.testing.assert_array_equal(q.parts(y,f,g,T)[0][:8],q.parts(y[:8],f[:8],g[:8],T[:8])[0])


def test_points():
    f=np.ones((2,3))
    g=f/[1.,.6,1.3]
    y=np.array([[.2,3,1.],[np.nan,1.,0.]])
    T=f[...,None]*np.ones(3)
    z,c=q.parts(y,f,g,T)
    assert (z[:,:,:3]==0).all() and (z[:,:,6]>=0.).all() and c.sum()==3
    a=np.where(y>0,y,1.)
    def L(x):
        return a/x-np.log(a/x)-1.
    d=np.where(y>0,L(f)-L(g),0.)/(3*(y>0).sum(axis=0))
    np.testing.assert_allclose(z[:,:,7],d,atol=1.e-14)
    np.testing.assert_allclose(z[:,:,3]-z[:,:,6],d,atol=1.e-14)
    assert len(list(q.report(y,f,g,T,f<0,[('t',np.arange(3))])))==4


def test_bounds():
    u=np.array([[[1,0,-1],[0,2,1]],[[2,1,0],[1,-1,2]]])
    out=q.bounds(u)
    for axis,classes in [('all',[0]*4),('day',[0,0,1,1]),('row',range(4))]:
        scores=[sum(x[w[k]] for x,k in zip(u.reshape(-1,3),classes))
                for w in itertools.product(range(3),repeat=max(classes)+1)]
        assert [out['lo_'+axis],out['hi_'+axis]]==[min(scores),max(scores)]
    assert out['lo_all']>out['lo_day']>out['lo_row']
    assert out['hi_all']<out['hi_day']<out['hi_row']
