import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue712 as proj, screen712 as run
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



def test_empty():
    v=np.full((30,17),np.datetime64('NaT','D'))
    x=np.full(v.shape,2,dtype='u1')
    active,n,table=proj.fit(v,x,x)
    assert not active and n.sum()==0 and np.all(table==.5)
    assert np.all(proj.bounds(proj.issue(table,x).reshape(-1,3),x.ravel())[:,6:]==0)
    for t in (0,1):
        a=np.full(v.shape,t,dtype='u1')
        v[:]=np.arange(30)[:,None].astype('datetime64[D]')
        assert not proj.fit(v,a,a)[0]


def test_extremes():
    v=np.tile(np.arange(30).astype('datetime64[D]')[:,None],(1,17))
    x=(np.arange(v.size).reshape(v.shape)%2).astype('u1')
    z=1-x
    x[:,1]=0
    z[:,2]=2
    assert not proj.fit(v,x,z)[0]
    z[:,2]=0
    ready,n,tab=proj.fit(v,x,z)
    assert ready and n[1,1]==0 and n[0,1]==30
    assert np.all(tab[2,:,1]==tab[2,:,0])
    assert tab[1,1,2]==tab[1,1,0] and tab[1,1,1]==(tab[1,1,0]*22)/22
    assert tab[0,0,2]==1 and tab[1,0,2]==0
    assert tab[0,0,0]==(15+22*240/510)/52
    assert tab[0,0,1]==(15+22*tab[0,0,0])/37
    with pytest.raises(ValueError):
        proj.issue(tab,x+2)


def test_brute():
    f=np.array([[.4,.7,.1],[.5,.1,.9],[.1,.1,.1]])
    ranges=proj.bounds(f,np.full(3,2))
    for j,(a,b) in enumerate([(0,1),(0,2),(2,1)]):
        raw=np.array([(f[:,a]-t)**2-(f[:,b]-t)**2 for t in (0,1)])
        np.testing.assert_allclose(ranges[:,6+2*j:8+2*j],np.sort(raw,axis=0).T,atol=1.e-15)
    days,m=proj.mean_by_group(ranges,[1,1,2])
    np.testing.assert_allclose(m.mean(0),ranges[0]/4+ranges[1]/4+ranges[2]/2)


def test_cut():
    names,p,d=fixture()
    cut,t=d[261],d[270]
    hist=d[160:261]
    a=proj.stripped(p,names,hist,cut,t)
    for sub in [p[p.date<t],p.assign(rv=np.where(p.date<t,p.rv,4.0)),p[p.date<=t]]:
        b=proj.stripped(sub,names,hist,cut,t)
        for jk in b:
            np.testing.assert_array_equal(a[jk],b[jk])
    v,_,_=proj.prefix(p,names,hist,cut)
    assert (v[~np.isnat(v)]<cut).all() and np.isnat(v[-1]).all()
    assert v[-23,0,2]==d[260]
    assert not np.any(v[:,0]==np.datetime64('2015-01-20'))
    assert np.isnat(v[8,2]).all()


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    tag='full' if yr==2016 else 'T2019'
    a,b,c=run.branch(tag,yr,panel)
    assert len(b)==17*len(a)==153*len(run.blocks(yr))
    assert len(c)==sum(r['dates'] for r in a)
    assert all(r['win']==0 and r['qp_lo']==0 for r in a if r['block']=='2015Q1')
    assert all(r['requests']==r['pairs']+r['absent'] and r['qp_lo']<=r['qp_hi'] for r in a)
    assert {r['channel'] for r in a if r['block']==str(yr) and not r['active']}=={'V'}
    panel.loc[panel.ticker.eq('T08')&panel.date.isin(d[190::9]),'rv']=50.
    a,b,c=run.branch(tag,yr,panel)
    assert all(r['active'] for r in a if r['block']==str(yr))
