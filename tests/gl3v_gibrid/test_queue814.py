import numpy as np
from models_v2.gl3v.gibrid import queue814 as r
from test_queue813 import sample


def positions(n):
    x=np.full((4,5,51,2),-1,dtype='<i8')
    x.reshape(4,255,2)[:,:n,:]=1
    s=np.zeros(36,dtype='<i8')
    r.features(x,s)
    return s


def test_threshold():
    assert positions(119)[1]==1 and positions(120)[1]==2
    x=np.zeros((4,5,51,2),int)
    for j in range(5):
        x[:,j,10*j:10*j+10]=-1
    s=np.zeros(36,dtype='<i8')
    r.features(x,s)
    assert s[1]==2 and (x[:,:,:,0]>=0).all((0,1)).sum()==1


def test_time():
    z=np.zeros((20,4),int)
    assert r.decompose(z)==(0,)*7
    z[0]=[1,10,1,10]
    assert r.decompose(z)==(1,0,0,0,0,1,0)
    z[2]=[10,1,-10,-1]
    assert r.decompose(z)==(2,-1,0,-1,0,5,0)
    z[2,2]=-8
    assert r.decompose(z)==(2,-1,1,-1,0,4,1)


def test_cut():
    d=np.arange('2015-03-01','2015-03-25',dtype='datetime64[D]')
    f=sample(d,51)
    ref=r.personal(d,f,d[:21])
    f.loc[f.timestamp>=d[20],'low']=0
    np.testing.assert_array_equal(ref,r.personal(d,f,d[:21]))
    np.testing.assert_array_equal(ref,r.personal(d[:20],f[f.timestamp<d[20]],d[:21]))
    r.summarize(ref,r.prev.personal(d,f,d[:21]))


def test_deletions():
    rng=np.random.default_rng(814)
    z=rng.integers(1,21,(20,4))
    z[:,2:]%=z[:,:2]
    n,g,d,w,*flags=r.decompose(z)
    for i in range(n):
        actual=z.copy()
        actual[i]=0
        assert flags[r.decompose(actual)[2]+1]&(1<<i)
    codes=np.array([[1,1,1],[1,0,-1],[-1,-1,-1],[0,0,-1]])
    other=[(codes[:,1:]==x).any(1) for x in (-1,0,1)]
    parts=r.describe(codes[:,0],other)
    assert [a.sum() for a in parts]==[2,1,1,1,1,1]


def test_positions():
    rng=np.random.default_rng(814)
    seen=set()
    for _ in range(100):
        z=rng.integers(0,80,(4,5,51,2))
        s=np.zeros(36,dtype='<i8')
        r.features(z,s)
        for k in range(5):
            drop=np.delete(z,k,axis=1).sum(axis=(1,2))
            assert r.geometry(drop)[2:]==(s[18+k],s[24+k])
            if s[17]:
                seen.add(s[17]*s[18+k])
    assert seen=={-1,0,1}
