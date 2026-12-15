import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue720 as proj, screen720 as run
def fixture(yr=2016):
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.bdate_range('2014-06-02',str(yr)+'-12-31')
    rng = np.random.default_rng(619)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.35*rng.normal(size=len(d)*17))))
    x['jump'] = rng.random(len(x))*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.isin(d[[168,173]]))]
    x.loc[(x.ticker=='T03')&x.date.eq(d[172]),['rv','jump']] = 0.
    return names,x,d.to_numpy('datetime64[D]')



def fixture_curve():
    return np.ones((3,17,3)),np.ones((3,17,2))


def test_flat():
    f,b=fixture_curve()
    flags,values=proj.shape(f,b)
    assert not values.any()
    assert not flags[:,:,1:6].any() and flags[:,:,0].all()
    f[0,0,2]=.75
    a,y=proj.shape(f,b)
    assert y[0,0,0]>0 and a[0,0,1]==0
    f[0,0,2]=0
    with pytest.raises(ValueError):
        proj.shape(f,b)


def test_center():
    f,b=fixture_curve()
    f[:,0]=[4,3.8,2.]
    f[:,1]=[.5,.55,1.2]
    b[1:]=0
    a,y=proj.shape(f,b)
    assert a[0,1,1]==-1 and a[0,0,1]==1 and not a[1:,:,1].any()
    assert y[0,0,0]>0 and y[0,0,1]>0 and y[0,1,1]<0
    u,v=proj.shape(f*8,b*8)
    np.testing.assert_array_equal(a,u)
    np.testing.assert_allclose(y,v,atol=1.e-13)


def test_peer():
    f,b=fixture_curve()
    f[:,0]=[2,1.6,1.]
    f[:,1]=[2,1.,2.]
    a,y=proj.shape(f,b)
    assert a[0,0,3] and a[0,0,5] and not a[0,0,4]
    np.testing.assert_allclose(y[:,0,-2:],1.)
    np.testing.assert_allclose(y[:,0,2],.6/2.6)
    f[:,1,1]=2.-1.e-12
    a,y=proj.shape(f,b)
    assert not a[:,0,3].any() and not y[:,0,2].any()


def test_centers():
    names,p,d=fixture()
    days=d[[0,21,22,44,170,208,259]]
    a=proj.centers(p,names,days)
    assert not a[:2].any() and not a[2,:,1].any()
    assert a[2,:,0].min()>0 and a[3].min()>0
    for t,b in zip(days,a):
        for part in (p[p.date<t],p.assign(rv=np.where(p.date<t,p.rv,4.))):
            np.testing.assert_array_equal(b,proj.centers(part,names,np.array([t]))[0])


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,p,d=fixture(yr)
    rng=np.random.default_rng(42)
    tag='full' if yr==2016 else 'T2019'
    archive={}
    for b in run.blocks(yr):
        inside=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in (1,5,22):
            archive[tag,h,str(b)]={'XP':np.exp(rng.normal(size=(inside.sum(),17)))}
    result,s,t=run.branch(tag,yr,p,archive)
    assert len(s)==17*len(run.blocks(yr)) and len(t)==3*len(run.blocks(yr))
    assert len(result)==17*(d>=np.datetime64('2015-01-01')).sum()
    assert all(r['minimum']==0 for r in t if r['block']=='2015Q1')
    f=rng.lognormal(size=(21,17,3))
    a=proj.shape(f,np.ones((21,17,2)))
    f[15:]*=rng.lognormal(size=f[15:].shape)
    for n in (15,21):
        for x,y in zip(a,proj.shape(f[:n],np.ones((n,17,2)))):
            np.testing.assert_array_equal(x[:15],y[:15])
