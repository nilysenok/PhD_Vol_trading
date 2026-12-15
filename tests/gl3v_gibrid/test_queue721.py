import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue721 as proj, screen721 as run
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


def test_invert():
    a=np.linspace(-.9,1,17)
    b=np.linspace(-.5,0,17)
    k=np.linspace(-10,-5,17)
    u=np.exp(-.2*np.array([0,4,21]))
    f=np.exp(k[:,None]+a[:,None]*u+b[:,None]*u**2)
    for v,w in zip(proj.invert(f[None]),[k,a,b]):
        np.testing.assert_allclose(v[0],w,atol=1.e-12)
    flag,data=proj.shape(f[None],np.zeros((1,17,2)))
    assert not flag[:,:,:2].any() and not data[:,:,7:10].any()


def test_deletions():
    f,b=fixture_curve()
    f[:,0]=[2,1.6,1.]
    f[:,1]=[2,1.,2.]
    flags,data=proj.shape(f,b)
    assert flags[0,0,2]==1 and not flags[0,0,3]
    assert not data[0,0,15:].any()
    f[:,2]=[2,1.,.01]
    flags,data=proj.shape(f,b)
    assert flags[0,0,3] and flags[0,0,4]
    assert data[0,0,15]<0<data[0,0,16]
    f[:,0]=[1,2,100.]
    alt=proj.shape(f,b)[1]
    np.testing.assert_allclose(alt[:,0,10:14],data[:,0,10:14])
    other=proj.shape(f*8,b*8)[1]
    np.testing.assert_allclose(alt[:,:,1:],other[:,:,1:],atol=1.e-12)


def test_balance():
    a=np.full((2,17),.01)
    a[1,1]=-.2
    r,l,h,c=proj.balanced(a)
    assert r[1,0]<0 and h[1,0]>0 and c[1,0]==0
    np.testing.assert_allclose(c[0],.01)
    a[:]=0.
    a[:,3]=.8
    assert not proj.balanced(a)[3].any()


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
