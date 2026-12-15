import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue799 as r


def bars(d,slots,prices):
    return pd.DataFrame(dict(timestamp=[pd.Timestamp(x)+pd.Timedelta(minutes=k) for x in d for k in slots],
                             close=np.tile(prices,len(d))))


def test_disjoint():
    d=np.arange('2015-03-01','2015-04-01',dtype='datetime64[D]')
    f=bars(d,[600,610,1090,1100],[2.,1.,5.,4.])
    z=r.measure(f,d)
    assert (z[:,0]==2).all() and (z[:,1]<0).all()
    assert (r.final(d,r.old.endpoints(f,d),d[22:])==1).all()
    missing=f[f.timestamp.dt.hour<17]
    a=r.measure(missing,d)
    assert (a[:,0]==1).all() and not np.isfinite(r.old.endpoints(missing,d)[:,1]).any()
    assert not r.query(d,z,d[:22]).any()
    z[5]=0
    assert not r.query(d,z,d[22:28]).any()


def test_full_and_future():
    d=np.arange('2015-03-01','2015-04-01',dtype='datetime64[D]')
    f=bars(d,range(600,1101,10),np.arange(100,151,dtype=float))
    s=d[[22]]
    window=r.query(d,r.measure(f,d),s)
    p=r.old.endpoints(f,d)
    assert (window[:,:22]==50).all()
    assert r.geometry(window)[0][0]==r.old.query(d,p,s)[0][0,4]
    f.loc[f.timestamp>=pd.Timestamp(s[0]),'close']=100.
    np.testing.assert_array_equal(window,r.query(d,r.measure(f,d),s))
    cut=f[f.timestamp<pd.Timestamp(s[0])]
    np.testing.assert_array_equal(window,r.query(d[:22],r.measure(cut,d[:22]),s))
    assert not r.measure(f[f.timestamp>=pd.Timestamp(s[0])],d[22:])[:,1].any()


def test_codes():
    t=np.zeros((2,44),dtype=int)
    t[:,22:]=[1,-1]*11
    t[1,22:]=t[1,22:][::-1]
    codes,a,*_=r.geometry(t)
    for k in range(2):
        assert codes[k]==r.old.records(np.cumsum(t[k,22:]))[0]
    assert (a.sum(1)==1).all() and codes[0]!=codes[1]


def test_maximum_and_age():
    for h in r.H:
        z=np.sqrt(h*(h+1)*np.log1p(1/h))
        w=r.weight(np.array([0.,z/2,z,z*2]),h)
        assert w[0]==0 and w[2]==1 and max(w[1],w[3])<1
    w=np.tile(np.arange(7)/6,(2,3))
    a=(w>.5).astype(int)
    u,v=r.age(w,a)
    assert (u>v).all() and (u<=.25).all()
    q=np.repeat([[0.,.5,1.]],7,axis=1)
    np.testing.assert_array_equal(r.age(q,a[:1]),0.)
