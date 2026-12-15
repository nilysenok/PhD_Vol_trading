import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue766 as r,queue746 as prev
from models_v2.gl3v.gibrid.queue765 import U


def test_masks():
    z=np.zeros((4,32),dtype='i8')
    z[:,0]=[0,2,24,24]
    z[:,2]=[0,0,8,9]
    z[-2:,1]=1
    assert [r.observed(z,k).sum() for k in 'lsw']==[3,1,2]
    z[1,3]=2
    z[2,7]=U//2
    z[2,8]=3
    assert r.design(z,'l',False)[2]==[U,0,0]
    assert r.design(z,'w',False)[8]==[2,0]
    assert r.design(z,'s',True)[7]==[9*U//16]
    assert r.design(z[:1],'l',True)==[]


def test_rank():
    with r.mp.workdps(72):
        z=np.zeros((20,32),dtype='i8')
        z[:,0]=24
        z[:,7]=U
        obs=r.geometry(z,'l',True)
        assert obs['rank']==obs['without']==1 and obs['rms']==0.
        z[::2,7]=-U
        assert r.geometry(z,'l',True)['rms']==1.
        z[:,5]=z[:,7]
        assert r.geometry(z,'l',True)['rms']==0.
        a=np.random.default_rng(42).integers(-U,U,size=(50,32))
        a[:,0]=np.arange(50)%24+1
        a[:,3:5]=np.arange(100).reshape(50,2)%7
        a[:,4]=a[:,4]**2
        obs=r.geometry(a,'l',True)
        assert obs['rank']==10 and obs['without']==9 and obs['rms']>0


def test_labels():
    d=np.datetime64('2015-01-01')+np.arange(30)
    f=pd.concat([pd.DataFrame(dict(ticker=k,date=d,rv=1.,jump=.5)) for k in 'AB'],ignore_index=True)
    f=f.drop(index=31)
    names=['A','B']
    s=d[:1]
    y,v,j=r.targets(f,s,names,1)
    assert v[0,0]==d[1] and v[0,1]==d[2]
    with pytest.raises(ValueError):
        r.check(y,v,j,v+1)
    with pytest.raises(ValueError):
        r.check(y,v,j*3,v)
    f.loc[f.date>pd.Timestamp(d[2]),['rv','jump']]=[6.,2.]
    for frame in [f,f[f.date<=pd.Timestamp(d[2])]]:
        for lhs,rhs in zip((y,v,j),r.targets(frame,s,names,1)):
            np.testing.assert_array_equal(lhs,rhs)


def test_support():
    t=np.datetime64('2016-02-01')+np.arange(24)
    s=np.repeat(t,17)
    i=np.tile(np.arange(17),len(t))
    x=np.zeros((len(i),32),'i8')
    x[:,0]=24
    j=np.repeat(np.arange(len(t))%2,17)
    y=j+1.
    v=s+22
    a=(s,v,i,x,y,j)
    assert r.profile(a,'l')[2:]==(True,True)
    with pytest.raises(ValueError):
        prev.support([a],v.max())
    assert prev.support([a],v.max()+1)['days']==24
    v[j>0]=v.max()
    info,c,ok,_=r.profile(a,'l')
    assert not ok and info['positive']==1 and c[:,2].sum()==204
    assert r.profile(None,'s')[0]['days']==0
    assert r.profile(a,'w')[1].sum()==0


def test_query():
    d=np.datetime64('2015-01-01')+np.arange(30)
    f=pd.DataFrame(dict(ticker='A',date=d))
    x=np.ones((30,32),dtype='i8')
    old=r.angles.query(f,x,d[[24]])
    x[24:]=0
    assert np.array_equal(old,r.angles.query(f,x,d[[24]]))
    assert np.array_equal(old,r.angles.query(f.iloc[:24],x[:24],d[[24]]))


def test_repeated_control():
    with r.mp.workdps(72):
        z=np.random.default_rng(16).integers(-U,U,size=(50,32))
        z[:,0]=24
        z[:,2]=np.arange(len(z))%7+9
        z[:,3:5]=np.abs(z[:,3:5])%8
        w=r.design(z,'s',True)
        assert w[0]==w[1]
        a=r.geometry(z,'s',True)
        assert a['rank']==len(w)-1 and a['without']==len(w)-2 and a['rms']>0
        z[:,25]=0
        b=r.geometry(z,'s',True)
        assert b['rank']==b['without']==a['without'] and b['rms']==0
