import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid import queue795 as r


def ranks():
    return np.random.default_rng(795).integers(-1,2,(3,17,22))


def test_coincidence():
    z=np.tile(np.repeat([-1,1],11),(2,17,1))
    z[1,8:]*=-1
    f=r.features(z,np.ones((2,17),bool))
    assert not f[:,:,1].any() and not f[:,:,4:6].any()
    assert f[0,0,6]>0>f[1,0,6]
    assert f[0,2,6]!=f[0,2,10]


def test_projection_and_reversal():
    b=ranks()
    _,c,t,d,h=r.moments(b)
    _,c2,t2,d2,h2=r.moments(b[...,::-1])
    np.testing.assert_array_equal([c,t,d,h],[c2,-t2,d2,h2])
    u=22*b-b.sum(-1,keepdims=True)
    v=u*r.V-(u*r.W).sum(-1,keepdims=True)*r.W
    for j in range(17):
        donors=[i for i in range(17) if i!=j]
        a=sum((v[:,i]*v[:,k]).sum(-1) for i in donors for k in donors if k!=i)
        np.testing.assert_array_equal(a,r.V*h[:,j])


def test_shift_mean():
    b=ranks()[0,:2]
    all_b=np.array([[np.roll(b[0],i),np.roll(b[1],j),np.zeros(22,int)] for i in range(22) for j in range(22)])
    _,c,t,d,h=r.moments(all_b)
    for x in (c,t,d,h):
        assert x[:,2].sum()==0


def test_future_and_donors():
    days=np.arange('2014-12-01','2015-03-01',dtype='datetime64[D]')
    rv=np.random.default_rng(795).random((len(days),17))
    rv[:23,0]=0
    rv[4,3]=np.nan
    s=days[23:24]
    f,ix=r.query(days,rv,s)
    assert len(ix)==23 and list(f[0,0,:4])==[1,0,0,15]
    assert list(f[0,3,:4])==[0,0,0,16]
    rv[23:]=33
    for x,y in [(days,rv),(days[:23],rv[:23])]:
        np.testing.assert_array_equal(f,r.query(x,y,s)[0])
    for j in range(17):
        a=rv.copy()
        for v in (33,np.nan):
            a[:,j]=v
            np.testing.assert_array_equal(f[:,j,3:],r.query(days,a,s)[0][:,j,3:])
    np.testing.assert_array_equal(np.roll(f[:,:,0],2,axis=1),r.query(days,np.roll(rv,2,axis=1),s)[0][:,:,0])
    rv[0,:9]=np.nan
    g=r.query(days,rv,s)[0]
    assert not g[...,4:].any() and g[...,0].sum()==8
    assert not r.query(days,rv,days[:23])[0].any()


def test_irao_and_alphabet():
    a=pd.DataFrame(dict(date=pd.to_datetime(['2015-01-20']*2),rv=[100.,0.],ticker=['IRAO','A']))
    names,d,x=r.prepare(a)
    assert names==['A','IRAO'] and np.isnan(x[0,1]) and x[0,0]==0
    b=ranks()
    ok=np.ones(b.shape[:2],bool)
    z=r.features(b,ok)
    shift=np.stack([np.roll(b[:,j],j+1,axis=-1) for j in range(17)],axis=1)
    np.testing.assert_array_equal(z[:,:,:2],r.features(shift,ok)[:,:,:2])
    np.testing.assert_array_equal(z[:,:,10:],r.features(shift,ok)[:,:,6:10])
    np.testing.assert_array_equal(z[:,:,:10],r.features(b[:,::-1],ok)[:,::-1,:10])
