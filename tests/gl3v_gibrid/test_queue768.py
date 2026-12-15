import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue768 as r


def test_fibre():
    n=np.ones(8,dtype=int)
    assert r.fibre(n.tolist())[-2:]==[2,0]
    assert r.fibre([0]*8)[-2:]==[0,0]
    assert r.fibre([10,0,0,0,0,0,0,10])[-2:]==[0,0]
    for t in (1,-1):
        m=n+t*np.array(r.SIGN)
        for j in range(3):
            assert (m.reshape(2,2,2).sum(j)==2).all()
        assert r.fibre(m.tolist())[-2:]==[2,t*r.U//8]


def test_chronology():
    c,b,a,i,p,v=np.random.default_rng(42).integers(2,size=(6,50)).astype(bool)
    v[:]=True
    v[12]=False
    z=r.statistics(c,b,a,i,p,v)
    assert sum(z[:8])==49 and sum(z[30:38])==45
    assert z[-1] and z[-2]
    assert r.statistics(c,b,a,p,i,v)[-2]==-z[-2]
    x=r.statistics(*(arr[::-1] for arr in (c,b,a,i,p,v)))
    assert x[:30]==z[:30] and x[-1]==-z[-1]


def test_peers():
    cube=np.ones((3,51))
    x=np.zeros((10,50),dtype=int)
    x[:5]=-1
    y=r.daily(np.datetime64('2015-01-19'),cube,x)
    assert (y[:5,20]==50).all() and (y[5:,21]==50).all()
    assert (y[:,0]==50).all() and (y[:5,31]==48).all() and (y[5:,30]==48).all()
    assert not r.daily(r.BROKEN,cube,x).any()
    assert not r.daily(np.datetime64('2015-01-21'),cube,x[:9]).any()
    x[4,12]=r.NA
    cube[1,8]=np.nan
    assert (r.daily(np.datetime64('2015-01-21'),cube,x)[:,0]==47).all()


def test_cut():
    days=pd.date_range('2015-01-15',periods=5,freq='2D')
    d=pd.DataFrame(dict(date=days,ticker='ONE'))
    x=np.arange(len(d)*53).reshape(-1,53)
    s=np.array(['2015-01-19'],dtype='datetime64[D]')
    z=r.query(d,x,s)
    assert np.array_equal(z[0,0],x[1])
    x[2:]=1
    d.loc[3:,'date']+=pd.Timedelta(days=12)
    assert np.array_equal(z,r.query(d,x,s))
    assert np.array_equal(z,r.query(d.iloc[:2],x[:2],s))
    with pytest.raises(ValueError):
        r.external('2019-12-31')
