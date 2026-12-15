import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue707 as proj, screen707 as run
from models_v2.gl3v.gibrid.queue687 import features,calendar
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



def test_bounds():
    d=np.arange(100).astype('datetime64[D]')
    x=np.zeros((100,51))
    rv=np.ones(100)
    ix=[43,44,65,66,87,88]
    def flag():
        return proj.masks(d,x,rv,'ONE',d[ix])
    assert flag()[:,1].tolist()==[0,1,1,1,1,1]
    assert flag()[:,3].tolist()==[0,0,0,1,1,1]
    assert flag()[:,5].tolist()==[0,0,0,1,1,1]
    assert flag()[:,7].tolist()==[0,0,0,0,0,1]
    x[22,4]=np.nan
    assert flag()[-1].tolist()==[1,1,1,1,1,0,1,0]
    x[:]=0.
    rv[:22]=0.
    assert flag()[-1].tolist()==[1,1,1,1,1,1,0,0]
    assert proj.coverage(x)['run']==100


def test_formula():
    r=np.random.default_rng(42)
    a=r.uniform(size=(44,51))
    e=r.uniform(size=51)
    q,h,w=proj.statistics(a[-22:])
    s,s17,k,v,v17=proj.address(e,1.,q)
    z=1./(51*q)
    u=np.array([np.roll(z,j)@e for j in range(51)])
    t=np.array([np.r_[z[0],np.roll(z[1:-1],j),z[-1]]@e for j in range(49)])
    assert s==pytest.approx(np.log((1+u[0])/(1+u.mean())))
    assert s17==pytest.approx(np.log((1+u[17])/(1+u.mean())))
    assert v==pytest.approx(np.log((1+t[0])/(1+t.mean())))
    assert v17==pytest.approx(np.log((1+t[17])/(1+t.mean())))
    assert abs(s+k-np.log((1+u[0])/(1+e.sum())))<1.e-13
    np.testing.assert_allclose(proj.measured(3*e,3.,a*2.),proj.measured(e,1.,a),atol=1.e-14)
    np.testing.assert_allclose(proj.measured(e,1.,a*0.),0.,atol=1.e-14)
    assert h>0 and w>=1/22


def test_influence():
    a=np.zeros((22,51))
    a[:,0]=np.arange(22)
    _,h,w=proj.statistics(a)
    assert h==0. and w>0.
    a[-1]=0.
    a[-1,1]=21
    _,b,z=proj.statistics(a)
    assert b>h and w==z
    a[:-1]=0.
    _,b,z=proj.statistics(a)
    assert b==pytest.approx(.5*50/51) and z==1.
    assert np.allclose(proj.address(np.zeros(51),1.,proj.profile(a)),0.)


def test_cut():
    names,p,d=fixture()
    v,y=calendar(p,names,d[200:253],d[253],False)
    assert y is None and np.isnat(v[-22:,0,2]).all()
    assert v[-23,0,2]==d[252]
    x=np.zeros((len(d),51))
    source=np.ones(len(d))
    ix=d.searchsorted(proj.BREAK)
    m=proj.masks(d,x,source,'IRAO',d)
    assert m[ix,7] and not m[ix+2,7]
    n=251
    x[n:]=np.nan
    source[n:]=0.
    for a,b in [(d,slice(None)),(d[:n],slice(n))]:
        np.testing.assert_array_equal(proj.masks(a,x[b],source[b],'IRAO',d[:n+1]),m[:n+1])


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    grid=run.inputs.mask(d,names,panel,np.ones((len(d),17,51)))
    a,q=run.branch('full',yr,panel,d,grid)
    assert len(a)==17*(yr-2014)
    assert len(q)==102*len(run.blocks(yr))
    assert a[0]['complete']==a[0]['days']-1
    for r in a:
        has_bad=(panel.ticker.eq(r['ticker'])&panel.date.eq(proj.BREAK)).any()
        assert r['complete']==r['days']-int(r['year']==2015 and has_bad)
    assert a[yr-2014]['ticker']=='T00' and a[yr-2014]['miss0']==1
    assert all(r['pooled']==0 for r in q if r['block']=='2015Q1')
    assert all(r['active'] for r in q if r['block']==str(yr))
