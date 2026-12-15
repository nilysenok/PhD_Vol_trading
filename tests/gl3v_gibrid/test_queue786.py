from math import exp,cos
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue786 as r


def noise(w):
    return np.diff(np.r_[0,w,0])


def gaussian(w,drift,variance,reverse):
    g=w[::-1] if reverse else w
    power=sum(a*a*v for a,v in zip(w,variance))+sum(a*a*v for a,v in zip(g,variance))
    return exp(-power/200)*cos(sum(w)*drift)


def test_weights():
    for w in (r.A,r.B,r.C,r.STAR):
        assert sorted(noise(w))==[-1]*4+[0]*2+[1]*4
        assert sum(x*x for x in w)==20
    # Touching endpoints can have different combined noise multiplicity.
    def shared(w):
        a,b=noise(w),noise(w)
        return a[-1]-b[0]
    assert abs(shared(r.A))==2 and shared(r.STAR)==0
    f=lambda w:gaussian(w,.03,[1]*9,False)
    assert f(r.A)==f(r.STAR)>f(r.B)==f(r.C)


def test_trend():
    v=list(range(1,10))
    f=lambda w,d:gaussian(w,0,v,d)
    assert f(r.A,True)==f(r.STAR,True)
    assert f(r.A,False)!=f(r.STAR,False)
    v=[0]*9
    v[5]=1
    assert f(r.A,False)>f(r.STAR,False) and f(r.B,False)==f(r.C,False)


def test_grid():
    x=[j-10 for j in range(50)]
    m=sum(v*v for v in x)
    assert r.measure(x,0,m)[:6]==[0,4,0,0,0,0]
    assert r.measure(x,m,m)[:3]==[1,4,2]
    for L in [1,m,10**18]:
        y=x[:9],x[-9:],L,m
        assert r.paired(*y)==r.paired(*y,force=True)
    x[6]=r.NA
    assert r.measure(x,m,m)[:3]==[1,3,1]
    x[10]=r.NA
    assert r.measure(x,m,m)[:3]==[1,2,0]
    assert r.measure([0]*50,m,0)[3:6]==[0]*3
    d=np.arange('2015-01-01','2015-02-13',dtype='datetime64[D]')
    assert not any(r.prior(d,[4]*len(d),'IRAO')[:42])


def test_cut():
    days=pd.date_range('2015-01-15',periods=5,freq='2D')
    d=pd.DataFrame(dict(date=days,ticker='ONE'))
    x=np.arange(len(d)*27).reshape(-1,27)
    s=np.array(['2015-01-19'],dtype='datetime64[D]')
    z=r.query(d,x,s)
    assert np.array_equal(z[0,0],x[1])
    x[2:]=1
    d.loc[3:,'date']+=pd.Timedelta(days=12)
    assert np.array_equal(z,r.query(d,x,s))
    assert np.array_equal(z,r.query(d.iloc[:2],x[:2],s))
