import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue775 as r,queue746 as prev,queue774 as x
from models_v2.gl3v.gibrid.queue759 import UNIT as U


def inputs():
    rows=np.zeros((100,55),dtype='i8')
    rows[:,0]=1
    rows[:,45:49]=np.random.default_rng(42).integers(U//4,size=(100,4))
    z0,z1,z2,z3=rows[:,45:49].T
    s=rows[:,45:49].sum(1)
    rows[:,51]=z2
    rows[:,52:55]=np.array([4*z0-s,2*z1-z2-z3,s-z2]).T
    return rows


def test_order():
    a=[1.,3.,5.,8.]
    b=[1.,5.,3.,8.]
    assert x.contrasts(a)==[x.contrasts(b)[j] for j in (0,2,1,3)]
    rows=inputs()
    got=r.design(rows,'b',1)
    assert got[-2]==(2*rows[:,47]-rows[:,46]-rows[:,48]).tolist()


def test_rank():
    with r.mp.workdps(72):
        rows=inputs()
        for k in x.KEYS:
            for strong in [0,1,2]:
                d=r.geometry(rows,k,strong)
                assert d['rank']==d['without']+int(strong<2)
                assert (d['rms']>0)==(strong<2)
            assert r.geometry(rows[:1],k,1)['rms']==0
            assert r.geometry(rows[:0],k,2)['n']==0


def test_horizon():
    d=np.datetime64('2015-01-01')+np.arange(30)
    f=pd.concat([pd.DataFrame(dict(ticker=k,date=d,rv=1.)) for k in 'AB'],ignore_index=True)
    f=f.drop(index=31)
    names=['A','B']
    s=d[:1]
    z=np.zeros((60,55),dtype='i8')
    z[:,43]=U
    y,v,j=r.targets(f,s,names,1,z)
    assert v[0,0]==d[1] and v[0,1]==d[2]
    assert (j[:,:2,0]==U).all() and not j[:,2:].any()
    z[32,43]=0
    with pytest.raises(AssertionError):
        r.targets(f,s,names,1,z)
    z[32,49]=U
    assert r.targets(f,s,names,1,z)[2][0,1,-1]==U
    old=x.query(f,z,d[[1]])
    z[32,0]=1
    assert np.array_equal(old,x.query(f,z,d[[1]]))
    assert np.array_equal(old,x.query(f.iloc[[0,30]],z,d[[1]]))


def test_support():
    t=np.datetime64('2016-02-01')+np.arange(4)
    s=np.repeat(t,17)
    i=np.tile(np.arange(17),len(t))
    z=np.ones((len(i),4),'i8')
    z[34:,1]=-1
    v=s+22
    a=(s,v,i,z,np.repeat([3.,2.,1.,1.],17),np.tile([U]+[0]*6,(len(i),1)))
    assert r.signs(a,'a')[1:]==(True,True)
    rec=next(r.profile(a,['T']))
    assert rec['t0']==3. and rec['r']==7. and rec['ap']==rec['an']==2
    with pytest.raises(ValueError):
        prev.support([a],v.max())
    assert prev.support([a],v.max()+1)['days']==4
    s[34:]=s[-1]
    assert not r.signs(a,'a')[1]
    assert next(r.profile(None,['T']))['n']==0
    assert not r.signs(None,'c')[1]
