from itertools import product, permutations
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue813 as r


def test_ties():
    assert r.rank([1,1,1,2])==(-1,-1,-1,3)
    for z in [[2,2,2,2],[0,1,2,3]]:
        assert r.residual(r.rank(z))==(0,0,0,0)
    a=r.rank([2,4,1,3])
    assert r.geometry(a,a)[:2]==(8000,0)
    assert r.geometry(a,tuple(-v for v in a))[:2]==(-8000,0)


def test_reflection():
    a=r.rank([1,3,2,4])
    x,y=[r.geometry(a,r.rank(z)) for z in [[1,2,4,3],[2,1,3,4]]]
    assert x[0]==y[0]==-1920 and abs(x[1])==2400 and x[1]==-y[1]
    assert x[3]==y[3]==2 and x[6]==4800 and x[7]==-y[7]


def test_fibres():
    ranks={r.rank(a) for a in product(range(4),repeat=4)}
    for a,c in product(ranks,repeat=2):
        i,j,K,k,wx,x,wl,l=r.geometry(a,c)
        both={(u,r.similarity(r.residual(a),r.residual(u))) for u in permutations(c)
              if r.dot(u,r.W)==r.dot(c,r.W)}
        assert len(both)==K and k==sum(b==i for _,(b,_) in both)
        assert abs(i)<=8000 and abs(x)<=K*wx and abs(l)<=k*wl


def test_time():
    u,v=[3,2,-1],[0,-1,1]
    w,t,w0,t0=r.time_range(u,v)
    assert t==8 and w0==t0==6
    swaps=[r.time_range([s*a for s,a in zip(sign,u)],
                        [s*b for s,b in zip(sign,v)])[1]
           for sign in product([-1,1],repeat=3)]
    assert max(swaps)==w and min(swaps)==-w
    assert min(swaps[4:])-min(swaps[:4])==2*w0
    assert r.time_range([1,1],[2,2])==(0,0,0,0)


def sample(axis,size):
    times=np.repeat(axis.astype('datetime64[m]'),size)+np.tile(np.arange(size)*10+600,len(axis))
    k=np.arange(len(times))
    return pd.DataFrame(dict(timestamp=times,open=5.,close=5.+k%3,high=7.+k%4,low=4.,volume=0.))


@pytest.mark.parametrize('size,status',[(23,1),(24,2),(51,2)])
def test_scope(size,status):
    d=np.arange('2015-03-01','2015-03-25',dtype='datetime64[D]')
    f=sample(d,size)
    a=r.personal(d,f,d[:21])
    assert a[-1,1]==status and (a[:-1,1]==0).all() and a[-1,2]==(1<<size)-1
    f.loc[f.timestamp>=pd.Timestamp(d[20]),'high']=555
    np.testing.assert_array_equal(a,r.personal(d,f,d[:21]))
    old=f[f.timestamp<pd.Timestamp(d[20])].copy()
    old[['open','close','high','low']]*=2
    np.testing.assert_array_equal(a,r.personal(d[:20],old,d[:21]))
    if size==24:
        assert r.personal(d,old.drop(index=1),d[20:21])[0,1]==1


def test_bad():
    d=np.arange('2015-01-01','2015-01-25',dtype='datetime64[D]')
    assert not r.personal(d,sample(d,51),d)[:,1].any()
