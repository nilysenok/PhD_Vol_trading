import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue770 as r


def archive():
    names=['n%d'%i for i in range(17)]
    s=np.array(['2015-02-01','2015-02-02','2015-02-05'],dtype='datetime64[D]')
    y=np.ones((3,17))
    y[0,0]=4.
    v=np.tile((s+1)[:,None],(1,17))
    v[1,16]+=1
    z=np.zeros((3,17,53),np.int64)
    x=np.ones((3,17,14),np.int64)
    x[1,:,-1]=-3000
    x[0,:,-1]=3000
    xp=np.ones_like(y)
    xp[0,0]=2.
    return names,s,y,v,z,x,xp


def test_past():
    names,s,y,v,z,x,xp=archive()
    sample=r.sample(names,s,y,v,z,x,xp,s[-1]+2)
    assert sample[7][0]==2 and sample[8][0]==1
    assert sample[8][1]==17/16 and sample[4][17]==15
    with pytest.raises(ValueError):
        r.sample(names,s,y,v,z,x,xp,s[-1]+1)
    xp[0,0]=0.
    with pytest.raises(ValueError):
        r.sample(names,s,y,v,z,x,xp,s[-1]+2)


def test_replay():
    names,s,y,v,z,x,xp=archive()
    def past(n):
        old=r.sample(names,s[:n],y[:n],v[:n],z[:n],x[:n],xp[:n],s[2])
        return r.prior.by_name([old],s[2])
    a,on,_=r.apply(past(2),x[:1],xp[1:2])
    assert on.sum()==16
    assert a['L_U'][0,0]==1.5
    assert abs(a['H_U'][0,0]-(1+0.5/12))<1.e-14
    assert a['L_M'][0,0]<a['L_U'][0,0]<a['L_F'][0,0]
    assert a['R_F'][0,16]==1
    y[2]=0
    x[2]=-1
    b,_,_=r.apply(past(2),x[:1],xp[1:2])
    for key in a:
        np.testing.assert_array_equal(a[key],b[key])
    c,on,_=r.apply(r.prior.by_name([],s[0]),x[:1],xp[:1])
    assert not on.any() and all(np.array_equal(val,xp[:1]) for val in c.values())


def test_sum():
    xp=np.arange(1,52,dtype=float).reshape(3,17)
    e=np.eye(3,17)*1000
    on=np.ones_like(e,bool)
    on[1,1:]=False
    on[2]=False
    f,n=r.relative(xp,on,e)
    assert n==1 and np.all(f>=0.5*xp) and np.all(f<=1.5*xp)
    assert np.array_equal(f[1:],xp[1:])
    np.testing.assert_allclose(f.sum(1),xp.sum(1))
    e[1,2]=np.nan
    with pytest.raises(ValueError):
        r.relative(xp,on,e)


def test_targets():
    _,s,y,v,z,x,xp=archive()
    y[2,0]=0.
    g=xp*1.1
    d=r.effects(y,v,x[...,0]>0,0,xp,g)
    gain=(y/xp-y/g-np.log(g/xp))
    gain=np.where(y>0,gain,0.)
    assert abs(d['gain']-(gain.sum(0)/(y>0).sum(0)).mean())<1.e-14
    assert d['actions']==51 and d['assessed']==50
