from fractions import Fraction as F
import pandas as pd
import numpy as np
from models_v2.gl3v.gibrid import queue798 as r


def bars(d):
    return pd.DataFrame(dict(timestamp=[pd.Timestamp(x)+pd.Timedelta(minutes=m) for x in d for m in (600,1100)],
                             close=np.tile([3.,4.],len(d))))


def test_exact_return():
    assert r.records([F(1),F(2),F(1)])==(1,1,-1)
    assert r.records([1,1,1])==(4,0,0)
    assert r.records(range(22))==(3**21-1,21,21)
    assert r.records(range(22,0,-1))==(0,21,-21)
    p=r.path([F(4),F(2),F(1,2)],[2,1,-1])
    assert p[1]!=p[4] and p[:3]==p[6:]


def test_clocks():
    d=np.arange('2015-01-01','2015-03-01',dtype='datetime64[D]')
    a=bars(d)
    f=r.endpoints(a,d)
    assert np.isnan(f[d==r.BAD]).all()
    z,v=r.query(d,f,d)
    assert not z[d<=r.BAD+22,:3].any()
    assert z[d==r.BAD+23,3].item()==1
    assert (z[-1,:7]==[1,1,1,1,3**21-1,21,21]).all()
    a=a[a.timestamp!=pd.Timestamp(d[-2])+pd.Timedelta(minutes=600)]
    x=r.query(d,r.endpoints(a,d),d)[0][-1]
    assert x[1]==1 and x.sum()==1


def test_removal_and_units():
    d=np.arange('2015-02-01','2015-04-01',dtype='datetime64[D]')
    x=np.random.default_rng(798).integers(3,14,(len(d),2)).astype(float)
    a=r.query(d,x,d)[0]
    np.testing.assert_array_equal(a,r.query(d,x*2**(np.arange(len(d))[:,None]%10),d)[0])
    for j in (23,50):
        np.testing.assert_array_equal(a[j],r.query(d[:j],x[:j],d[[j]])[0][0])
        b=x.copy()
        b[j:]=np.nan
        np.testing.assert_array_equal(a[j],r.query(d,b,d[[j]])[0][0])
    assert not r.query(d,x*0+1,d)[0][:,3:].any()


def test_exclude():
    f=np.zeros((1,17,13),int)
    f[:,:,3]=1
    f[0,:12,6]=-4
    f[0,12:,6]=5
    days=np.full((1,17),np.datetime64('2016-01-11'))
    days[0,0]+=1
    z=r.foreign(f,days)
    np.testing.assert_array_equal(z[0,1],[15,5,10])
    np.testing.assert_array_equal(z[0,0],0)
    f[0,1]=0
    np.testing.assert_array_equal(z[0,1],r.foreign(f,days)[0,1])
