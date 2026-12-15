import numpy as np
import pytest
from models_v2.gl3v.gibrid import queue778 as inp,queue779 as r

U=r.U


def sample():
    axis=np.datetime64('2015-04-01')+np.arange(12)
    at=np.array([3,5,7])
    w=np.zeros((3,42),dtype='i8')
    w[:,0]=[3,5,7]
    w[:,21]=[1,2,4]
    z=np.zeros((12,17,6),dtype='i8')
    z[[2,4,6],0,0]=[16*U,-16*U,16*U]
    y=np.ones((3,17))
    y[:,0]=[3.,5.,4.]
    y[0,1]=np.nan
    v=axis[at+1,None].repeat(17,axis=1)
    v[1,1]+=1
    return axis,at,w,z,inp.summary(w,z),y,v,np.ones_like(y)


def test_dual():
    args=sample()
    rec,tgt,stats,scale=r.collect(*args)
    assert rec[4,0,0]<0<tgt[4,0,0]
    assert stats[3,1,0]==2 and stats[3,0,0]==3
    assert stats[0,0,0]*51==scale
    for d in range(12):
        direct=sum(e*b for s,v,e,b in [(2,4,2,1),(4,6,4,-1),(6,8,3,1)] if d not in (s,v))
        assert (stats[0,0,0]-rec[d,0,0]-tgt[d,0,0])*51==direct*scale
    rows=list(r.records(list(range(17)),*args))
    assert rows[0]['G']==rows[17]['G']==1./51 and rows[0]['R_sign']==0


def test_sign():
    assert r.extremes([1,1],2,2,20)['sign']==0
    assert r.extremes([1,1],2,1,20)['sign']==1
    assert r.extremes([-1,-1],-2,1,20)['sign']==-1
    assert r.extremes([1,-1],0,0,20)['sign']==0


def test_dates():
    a=list(sample())
    a[6][0,0]=a[0][3]
    with pytest.raises(ValueError,match='target'):
        r.collect(*a)
    a=list(sample())
    a[2][0,0]=4
    with pytest.raises(ValueError,match='receipt'):
        r.collect(*a)


def test_prefix():
    axis,at,w,z,u,y,v,xp=sample()
    for j,t in enumerate(at):
        short=inp.summary(w[[j]],z[:t])
        z1=z.copy()
        z1[t:]=U
        assert np.array_equal(short,u[[j]]) and np.array_equal(short,inp.summary(w[[j]],z1))


def test_overlapping():
    a=list(sample())
    a[2][1,1]=3
    a[4]=inp.summary(a[2],a[3])
    rec,tgt,stats,scale=r.collect(*a)
    assert rec[2,0,0]*51==4*scale
    assert rec[4,0,0]*51==-2*scale
    assert stats[0,0,0]*51==5*scale
