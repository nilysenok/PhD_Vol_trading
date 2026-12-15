from itertools import combinations
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue724 as g


def direct(x):
    z=np.array(list(combinations(sorted(x),3)))
    w=z[:,2]-z[:,0]
    k=z[:,2]-2*z[:,1]+z[:,0]
    s=np.divide(k,w,out=np.zeros_like(k),where=w!=0).mean()
    return w.mean(),s,k.sum()/w.sum() if w.sum() else 0.


def test_deletions():
    a=np.array([np.arange(22.),np.ones(22),np.r_[np.zeros(21),123.],
                np.arange(22.)%6,np.random.default_rng(42).normal(size=22)])
    for x,res in zip(a,g.chunk(a)):
        v=np.array([direct(np.delete(x,i)) for i in range(22)])
        s=v[:,1]
        z=v[:,2]-s
        np.testing.assert_allclose(res,[*direct(x),s.min(),s.max(),z.min(),z.max()],atol=1.e-12)


def test_reflection():
    x=np.arange(22.)[None,:]**2
    w,s,t,*_=g.chunk(x)[0]
    a=g.chunk(x*2+10)[0]
    np.testing.assert_allclose(a[:3],[w*2,s,t])
    np.testing.assert_allclose(g.chunk(500-x)[0][:3],[w,-s,-t])
    assert s>0 and t>0


def test_common():
    x=np.arange(22.)[None,:]
    r=x*x+1.
    m=x+1.
    a=g.summaries(r,m)
    b=g.summaries(r+x**3,m+x**3)
    np.testing.assert_array_equal(a[:,7:11],b[:,7:11])
    m[:,0]=np.nan
    assert np.isnan(g.summaries(r,m)[0,8])


def fake():
    names=['IRAO']+list('ABCDEFGHIJKLMNOP')
    d=pd.date_range('2014-11-01',periods=180)
    panel=pd.concat([pd.DataFrame(dict(ticker=name,date=d,rv=1.+np.arange(len(d))))
                    for name in names])
    s=d[d.year==2015].to_numpy('datetime64[D]')
    return names,panel,s,np.ones((len(s),17,3))


def test_calendar():
    names,p,s,x=fake()
    a=g.windows(p,names,s,x,s)
    assert np.isnan(a[0][0]).all()
    assert not a[6][0].any()
    assert np.isnan(a[0][20,0,0,-1])
    assert np.isfinite(a[0][20,1,0,-1])
    assert a[1][20,0,0,-1]==a[0][20,1,0,-1]
    assert np.isfinite(a[0][44,:,:,:]).all()
    assert np.isnan(a[0][43,:,2,0]).all()
    altered=p[~((p.date==pd.Timestamp(s[-6]))&(p.ticker=='A'))]
    b=g.windows(altered,names,s,x,s[[-1]])
    assert b[2][0,0,1] and b[3][0,0,1]
    assert b[5][0,1,1,-1]==len(s)-8
    for name in names[2:6]:
        altered=altered[~((altered.date==pd.Timestamp(s[-6]))&(altered.ticker==name))]
    c=g.windows(altered,names,s,x,s[[-1]])
    assert np.isnan(c[1][0,0,0,-5])


def test_prefix():
    names,p,s,x=fake()
    z=s[60:61]
    full=g.windows(p,names,s,x,z)
    q=p[p.date<pd.Timestamp(z[0])]
    short=g.windows(q,names,s[:60],x[:60],z)
    x[60:]=100.
    p.loc[p.date>=pd.Timestamp(z[0]),'rv']=0
    poisoned=g.windows(p,names,s,x,z)
    for a,b,c in zip(full,short,poisoned):
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(a,c)
    assert np.isfinite(g.summaries(*short[:2])).all()
