import itertools
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue820 as r


def panel():
    names=list('ABCDEFGHIJKLMNOPQ')
    days=pd.date_range('2015-03-01',periods=60)
    data=pd.DataFrame(dict(ticker=np.repeat(names,60),date=np.tile(days,17),
                           rv=np.random.default_rng(37).uniform(.001,.01,17*60)))
    return data,names,days.to_numpy('datetime64[D]')


def test_center():
    rng=np.random.default_rng(108)
    z=rng.uniform(-1,1,(1,5,16))
    masks=np.array(list(itertools.combinations(range(16),8)))
    signs=np.full((len(masks),16),-1.)
    signs[np.arange(len(masks))[:,None],masks]=1.
    v,a=r.modes(np.broadcast_to(z,(len(signs),5,16)),signs)
    np.testing.assert_allclose(v.mean(0),0.,atol=1.e-14)
    np.testing.assert_allclose(a.mean(0),0.,atol=1.e-14)
    np.testing.assert_allclose(r.modes(z[:,::-1],signs[:1])[0],v[:1]*[1,1,-1],atol=1.e-14)
    w=np.arange(-2,3,dtype=float)
    proj=np.eye(5)-.2-np.outer(w,w)/10
    np.testing.assert_allclose(v[:,:2].sum(-1)+np.einsum('ij,tij->t',proj,a)/5,
                               np.trace(a,axis1=1,axis2=2)/5,atol=1.e-14)


def test_degenerate():
    z=np.zeros((1,5,16))
    z[0,:,3]=np.arange(-2,3)/3
    sign=np.array([[-1]*8+[1]*8])
    np.testing.assert_allclose(r.modes(z,sign)[1],0.,atol=1.e-14)
    z[:]=z[:,:,3:4]*sign
    a,b,c=r.modes(z,sign)[0][0]
    assert b>0 and abs(c)+abs(a)<1.e-13
    z[:]=np.arange(-2,3)[None,:,None]/3
    np.testing.assert_allclose(r.modes(z,sign)[0],0.,atol=1.e-14)


def test_origin_and_delay():
    data,names,days=panel()
    s=days[38:44]
    ok=np.ones((len(s),17),bool)
    a,c=r.build(data,names,s,ok)
    for k in range(len(s)):
        short=data[data.date<pd.Timestamp(s[k])]
        mutant=data.copy()
        mutant.loc[(mutant.date>=pd.Timestamp(s[k]))|(mutant.ticker=='A'),'rv']=1.e-6
        for frame in [short,mutant]:
            u,v=r.build(frame,names,s[[k]],ok[[k]])
            np.testing.assert_array_equal(a[k,0],u[0,0])
            np.testing.assert_array_equal(c[k,0],v[0,0])
    x=np.arange(102).reshape(6,17)/100
    y=x+1
    v=np.broadcast_to(s[:,None],ok.shape)
    for mask in [y>0,(y>1.3)]:
        score,d=r.score(x,y,v,np.ones_like(y),mask)
        assert score['score']==pytest.approx(d.sum())
        assert score['peak']==pytest.approx(d.sum(1).max())


def test_support():
    rng=np.random.default_rng(820)
    ok=np.ones((2,17),bool)
    z=rng.uniform(-1,1,(2,17,25))
    j=np.repeat(np.arange(17),45)
    s=np.tile(np.arange(45),17).astype('datetime64[D]')
    a=rng.uniform(-1,1,(len(j),25))
    h=[(s,s+22,j,a,rng.exponential(size=(len(s),3)))]
    assert not r.prepare([],s.max(),z,ok)[4].any()
    with pytest.raises(ValueError):
        r.prepare(h,s.max()+22,z,ok)
    meta=r.prepare(h,s.max()+23,z,ok)
    assert meta[4].all() and (meta[2]==17).all()
    assert abs(meta[5]).max()<=1
    assert (meta[3]!=0).all()
    a[:,19]=a[:,20]
    assert not r.prepare(h,s.max()+23,z,ok)[4][:,0].any()


def test_identity():
    rng=np.random.default_rng(7)
    w,u,y,t,f,g=rng.uniform(.01,2,(6,40))
    for base in (f,g):
        a,b,c,d,e=r.parts(w,u,y,t,f,base)
        np.testing.assert_allclose(a+b+c+d,w*(y/f-1),atol=1.e-13)
        if base is f:
            assert not c.any() and not e.any()
    _,b,c,d,e=r.parts(w,w,y,y,f,f)
    assert not np.any([b,c,d,e])
