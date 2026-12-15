import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue723 as g, pair591 as p


def test_band_and_midpoint():
    y=np.array([[1.,1.4,1.5,2.,1.]])
    f=np.ones_like(y)
    price=2*f
    a,_,keys=g.terms(y,f,price)
    assert keys['band'].tolist()==[[0,1,0,0,0]]
    assert a['q'][0,1]>0 and a['mae'][0,1]<0
    assert a['mae'][0,2]==a['rmse'][0,2]==0
    np.testing.assert_allclose(a['q']*5,y/2-np.log(2))


def test_units_and_order():
    rng=np.random.default_rng(45)
    y,f,h=np.exp(rng.normal(size=(3,21,17)))
    y[0,0]=0
    y[1,2]=np.nan
    w,profile,keys=g.terms(y,f,h)
    rev,_,flags=g.terms(y,h,f)
    alt,_,_=g.terms(32*y,32*f,32*h)
    for k in w:
        np.testing.assert_allclose(w[k],-rev[k],atol=1.e-14)
        np.testing.assert_allclose(alt[k],w[k]*(32 if k in ['mae','rmse'] else 1))
    np.testing.assert_array_equal(keys['band'],flags['band'])
    assert profile['n'][0]==20


def test_cold_and_scale():
    y=np.ones((32,17))
    w,_,flags=g.terms(y,y,y)
    assert not any(v.any() for v in w.values()) and not flags['band'].any()
    _,info,_=g.terms(y,y,y*0.9)
    np.testing.assert_allclose(info['shape'],0.,atol=1.e-14)
    assert (info['level']<0).all()
    g.terms(y,y,np.nextafter(y,2.))


def test_bad():
    a=np.ones((4,17))
    for triple in [(a*0,a,a),(a,a*0,a),(a,a,a[:2]),(a,a,a*np.inf)]:
        with pytest.raises(ValueError):
            g.terms(*triple)


def test_timing():
    names=list('ABCDEFGHIJKLMNOPQ')
    d=pd.date_range('2015-03-01',periods=69)
    data=pd.concat([pd.DataFrame(dict(date=d,ticker=name,rv=np.arange(len(d))+1.,jump=0.))
                    for name in names])
    query=d[28:31].to_numpy('datetime64[D]')
    old=p.query(data,query,names)['t']
    changed=data.copy()
    changed.loc[changed.date>=d[31],'rv']=1000.
    for frame in [data[data.date<d[31]],changed]:
        np.testing.assert_array_equal(old,p.query(frame,query,names)['t'])
    for h in (1,5,22):
        y,v=p.labels(data,query,names,h)
        assert np.all(v==query[:,None]+h)
        assert np.all(y[:,0]==np.arange(29,32)+h)
        short,_=p.labels(data[data.date<d[30+h]],query,names,h)
        np.testing.assert_array_equal(short[:2],y[:2])
        assert np.isnan(short[-1]).all()
