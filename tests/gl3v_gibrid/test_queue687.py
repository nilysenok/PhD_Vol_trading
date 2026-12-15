import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue687 as m


def fixture():
    rng=np.random.default_rng(687)
    d=pd.bdate_range('2015-01-01','2016-12-31').union(pd.DatetimeIndex(['2015-02-07']))
    names=['IRAO']+[f'T{i:02}' for i in range(16)]
    panel=pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,rv=rng.random(len(d)*17)))
    panel=panel.loc[~((panel.ticker=='T01')&panel.date.eq(d[8]))].copy()
    panel.loc[panel.date.eq(d[30]),'rv']=0.
    archive={}
    for b in m.blocks(2016)[:-1]:
        n=sum(d.to_period('Q')==b)
        for h in m.H:
            archive['full',h,str(b)]={k:np.exp(rng.normal(size=(n,17))) for k in ('T','XP')}
    return panel,archive,names,d.to_numpy('datetime64[D]')


def test_maturity():
    panel,_,names,d=fixture()
    v,y=m.calendar(panel,names,d[:40],d[40],True)
    assert np.isnat(v[8,2,0]) and v[7,2,0]==d[9]
    assert v[25,1,1]==d[30] and y[25,1,1]==0.
    assert np.isnat(v[18,1,2])
    ix=d.searchsorted(np.datetime64('2015-01-20'))
    assert np.isnat(v[ix-1,0,0]) and v[ix-1,1,0]==d[ix]
    with pytest.raises(ValueError):
        m.calendar(panel,names,d[10::-1],d[40],False)
    with pytest.raises(ValueError):
        m.calendar(panel,names,d[:41],d[40],False)
    bad=panel.copy()
    bad.loc[bad.date>=pd.Timestamp(d[40]),'rv']=-100.
    np.testing.assert_array_equal(y,m.calendar(bad,names,d[:40],d[40],True)[1])


@pytest.mark.parametrize('k','SVAK')
def test_projection(k):
    rng=np.random.default_rng(3)
    r=rng.random((8,17,3))
    L=m.operators()[k]
    w=m.features(1.+r,2.+r)
    out=dict(gradient=[],geometry=[])
    m.geometry({},r,w,list(range(17)),out)
    v=(np.einsum('si,ij->sj',r.reshape(8,51),L,optimize=False)).reshape(8,17,3)
    for i in range(17):
        for j in range(3):
            i0,j0=np.indices((17,3))
            select=dict(S=(i0!=i)&(j0==j),V=(i0==i)&(j0!=j),A=(i0!=i)&(j0!=j),K=(i0!=i)|(j0!=j))
            np.testing.assert_allclose(v[:,i,j],r[:,i,j]-r[:,select[k]].mean(1),atol=1.e-12)
    z=[a for a in out['geometry'] if a['channel']==k][0]
    assert z['energy']==pytest.approx((v*v).mean())
    assert z['cos'+k]==pytest.approx(1.)


def test_constant():
    r=np.ones((5,17,3))
    out=dict(gradient=[],geometry=[])
    m.geometry({},r,m.features(r,r),list(range(17)),out)
    for a in out['geometry']:
        assert a['peak'] is None and a['cosK'] is None
    with pytest.raises(ValueError):
        m.features(r,0.*r)
    large=r.copy()
    large[:,0]=np.exp(20.)
    large[:,1:]=np.exp(-20.)
    assert m.features(r,large)[0,0,0,2]==pytest.approx(32/17)


def test_branch():
    panel,archive,_,_=fixture()
    def execute(full):
        a=dict(support=[],geometry=[],gradient=[])
        m.branch('full',2016,panel if full else panel.drop(columns='rv'),archive,full,a)
        return a
    first=execute(False)
    assert not first['gradient'] and not first['geometry']
    extra=execute(True)
    assert len(extra['gradient'])==4*4*51
    assert first['support']==extra['support']
    assert [r['active'] for r in first['support']]==[0,1,1,1,1]
    archive['full',1,'2015Q4']['XP'][:]=8.
    new=execute(True)
    assert extra['gradient'][:-204]==new['gradient'][:-204]
    assert extra['support'][:-1]==new['support'][:-1]
    assert extra['gradient'][-204:]!=new['gradient'][-204:]


def test_gate():
    a=[dict(branch=k,active=int(j>0)) for k,yr in m.cache621.ENDS.items() for j in range(len(m.blocks(yr)))]
    assert m.sufficient(a)
    for idx in [1,4,17]:
        b=[dict(x) for x in a]
        b[idx]['active']=0
        assert not m.sufficient(b)
