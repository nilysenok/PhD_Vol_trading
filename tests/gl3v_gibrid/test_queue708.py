import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue708 as proj, screen708 as run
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



def small():
    d=np.arange(40).astype('datetime64[D]')
    x=np.full((40,51),np.nan)
    x[:,[0,10,42]]=np.array([3.,2.,1.])
    return d,x


def test_pairs():
    d,x=small()
    x[22,45]=1.
    x[0,45]=1.
    s,y=proj.features(d,x,d[22:24])
    assert not s[0].any()
    assert s[1].tolist()==[1,4,6,6,3,3,1,3,1]
    a,b,c=5/13,8/10,3/5
    assert y[1,0]==pytest.approx((a*a+b*b+c*c)/3)
    assert y[1,2]==pytest.approx((a*(b-c)+b*(a+c)+c*(b-a))/6)
    assert y[1,3]==pytest.approx((-b*a-c*b+a*c)/3)
    assert y[1,1]==0. and y[1,7]==4/51


def test_visibility():
    d,x=small()
    x[:11,42]=np.nan
    s,y=proj.features(d,x,d[23:24])
    assert y[0,1]==pytest.approx((8/10+3/5)/6)
    np.testing.assert_allclose(proj.features(d,-8*x,d[23:24])[1],y)
    x[:,42]=np.nan
    q,z=proj.features(d,x,d[23:24])
    assert q[0,4]==1 and q[0,6]==2 and not z.any()


def test_zero():
    d,x=small()
    x*=0.
    s,y=proj.features(d,x,d)
    assert s[-1,-1] and not y[:,:7].any()
    assert y[-1,-1]==3/51
    x[24]=np.nan
    s,y=proj.features(d,x,d)
    assert not s[25,-1] and s[26,-1]
    with pytest.raises(ValueError):
        proj.features(d[::-1],x,d)


def test_cut():
    _,p,d=fixture()
    names=sorted(p.ticker.unique())
    v,y=calendar(p,names,d[200:253],d[253],False)
    assert y is None and np.isnat(v[-22:,0,2]).all()
    assert v[-23,0,2]==d[252]
    x=np.random.default_rng(42).normal(size=(len(d),51))
    x[12::3,12]=np.nan
    t=250
    q=np.delete(d,242)
    a=np.delete(x,242,axis=0)
    expected=proj.features(q,a,d[:t+1])
    a[t-1:]=a[t-1:][::-1].copy()
    for stop in (t-1,len(q)):
        for y,b in zip(proj.features(q[:stop],a[:stop],d[:t+1]),expected):
            np.testing.assert_allclose(y,b,rtol=0,atol=1e-14)
    np.testing.assert_equal(expected[1][242],expected[1][243])


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    r=np.random.default_rng(708)
    arr=r.normal(size=(len(d),17,51))
    arr[r.random(arr.shape)<.1]=np.nan
    grid=run.inputs.mask(d,names,panel,arr)
    assert np.isnan(grid[d==np.datetime64('2015-01-20')]).all()
    a,q,c=run.branch('full' if yr==2016 else 'T2019',yr,panel,d,grid)
    assert len(a)==17*(yr-2014)
    assert len(q)==51*len(run.blocks(yr))
    assert all(r['pooled']==0 for r in q if r['block']=='2015Q1')
    assert all(r['active'] for r in q if r['block']==str(yr))
    assert all(r['names']==17 and r['passed'] for r in c)
    assert len(c)==(len(run.blocks(yr))-1)*3*12
