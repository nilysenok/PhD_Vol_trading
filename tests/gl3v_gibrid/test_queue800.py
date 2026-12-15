import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue800 as r,pair591 as p


def test_sides():
    z=np.ones((4,44),dtype=int)
    z[0,22:]=[1,-1]*11
    z[1,22:]=[1]*21+[-2]
    z[2,22:]=np.random.default_rng(800).integers(-6,7,22)
    z[3,22:]=[1]*22
    a,m=r.features(z,22)
    z[:,22:]*=-1
    b,n=r.features(z,22)
    np.testing.assert_allclose(a[:,:4],b[:,:4],atol=1.e-13)
    np.testing.assert_allclose(a[:,4:],-b[:,4:],atol=1.e-13)
    np.testing.assert_allclose(m[-1][:,-2:].sum(1),a[:,2],atol=1.e-13)
    np.testing.assert_allclose(a[3,2:],0.,atol=1.e-13)
    assert (m[-1][0,11:38:3].reshape(3,3)[:,2]>0).all()
    for i,steps in enumerate(-z[:,22:]):
        levels=np.cumsum(steps)
        w=r.track.weight(abs(levels[-1]-levels[:-1])/np.sqrt(np.mean(steps**2)),22)
        acc=np.zeros(2)
        for j in range(3):
            for sign in (-1,1):
                ix=[l for l in range(7*j,7*(j+1)) if np.sign(levels[-1]-levels[l])==sign]
                if not ix:
                    continue
                q=np.array([all(sign*(x-levels[l])>0 for x in levels[l+1:]) for l in ix])
                delta=w[ix]-w[ix].mean()
                acc+=4*sign*np.array([(q*delta).sum(),(np.roll(q,1)*delta).sum()])/21
        np.testing.assert_allclose(a[i,4:],acc,atol=1.e-13)


def test_cutoff():
    with pytest.raises(ValueError):
        r.rank_mask(np.array([2.,2.e-10]))
    v=np.arange(33,dtype=float)
    x=np.stack((v,v,v*0,v*0+1),axis=1)
    y=np.stack([v,np.cos(v)],axis=1)
    k,b,s,u,c,ok=r.project(x,y)
    assert k==2 and s[0]<1.e-7 and not ok
    y[:,0]=np.sin(v)
    assert r.project(x,y)[-1]
    y[:,0]=y[:,1]
    assert not r.project(x,y)[-1]


def test_transport():
    x=np.full(80,.9)
    assert r.solve(x,np.full(80,100.))==-.5
    assert r.solve(x,np.full(80,.01))==.5
    rng=np.random.default_rng(800)
    y,f,F=rng.lognormal(size=(3,80))
    a=rng.uniform(-.5,.5,80)
    g,u,t,v=r.transport(f,F,a)
    assert (abs(v)<=.5).all() and (abs(v*F/f)<=.5+1.e-14).all()
    def loss(price):
        return y/price-np.log(y/price)-1
    np.testing.assert_allclose(loss(F)-loss(t)-loss(f)+loss(u),np.log1p(F*v/f)-np.log1p(v),atol=1.e-12)


def test_b_and_time():
    names=[str(k) for k in range(17)]
    days=pd.date_range('2014-08-01',periods=90)
    q=pd.DataFrame(dict(ticker=np.repeat(names,len(days)),date=np.tile(days,17),
                        rv=np.tile(1.+np.arange(len(days)),17),jump=0.))
    s=np.array(['2014-10-01'],dtype='datetime64[D]')
    b=p.query(q,s,names)['B']
    j=days.searchsorted(pd.Timestamp(s[0]))
    assert (b==np.mean(np.arange(j-21,j+1))).all()
    mask=q.date>=pd.Timestamp(s[0])
    q.loc[mask,'rv']=1.e9
    for frame in [q,q[~mask]]:
        np.testing.assert_array_equal(b,p.query(frame,s,names)['B'])
    with pytest.raises(ValueError):
        r.prepare([(s,s+1,np.array([0]),np.ones((1,44)),np.ones(1))],s[0]+1,names,1)
    assert not r.prepare([],s[0],names,1)[-1]
