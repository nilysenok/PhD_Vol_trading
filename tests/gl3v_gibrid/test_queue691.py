import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue691 as m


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



def test_matching():
    panel,_,names,d=fixture()
    v,y=m.calendar(panel,names,d[:40],d[40],True)
    targets,index,summary=m.match(d[:40],v)
    assert targets[-1]==d[39] and d[40] not in targets
    assert summary['mixed']>0
    assert (index[0,2]!=index[0,0]).any()
    assert summary['cross']==0 and not summary['active']
    xp=np.ones_like(y)
    assert (m.aligned(index,y,xp)[targets==d[30],:,3]==0).all()
    y[tuple([index[0,0,0],0,0])]+=5
    with pytest.raises(ValueError,match='settlement'):
        m.aligned(index,y,xp)
    v[1,0,0]=v[0,0,0]
    with pytest.raises(ValueError,match='duplicate'):
        m.match(d[:40],v)


def test_announcements():
    a=np.ones((20,17,4))
    a[...,0]=1.25
    a[...,1]=1.125
    a[...,3]=1.5
    out=dict(energy=[],pairs=[])
    m.diagnose({},a,range(17),out)
    assert out['pairs'][0]['cos']==pytest.approx(1.)
    assert out['pairs'][18]['cos']==pytest.approx(1.)
    assert out['pairs'][36]['cos']==pytest.approx(1.)
    a[...,0]=1.
    m.diagnose({},a,range(17),out)
    assert out['pairs'][72]['cos']==pytest.approx(-1.)
    assert out['pairs'][90]['cos'] is None
    a[:]=1.
    a[1,0,3]=2.
    m.diagnose({},a,range(17),out)
    assert out['energy'][-1]['commonE']==pytest.approx(1/17)
    assert out['pairs'][108]['xy']==0.
    a[1,1,3]=2.
    m.diagnose({},a,range(17),out)
    assert out['pairs'][162]['peak']==pytest.approx(1.)
    assert out['pairs'][162]['lo']==out['pairs'][162]['hi']


def test_branch():
    panel,archive,_,_=fixture()
    def execute(full,p=panel):
        out=dict(support=[],energy=[],pairs=[])
        m.branch('full',2016,p if full else p.drop(columns='rv'),archive,full,out)
        return out
    a=execute(False)
    assert not a['pairs'] and a['support'][-1]['cross']>0
    b=execute(True)
    assert len(b['pairs'])==270
    assert a['support']==b['support']
    assert [r['active'] for r in a['support']]==[0,1,1,1,1]
    archive['full',1,'2015Q4']['XP'][:]=8.
    panel.loc[panel.date>=pd.Timestamp('2015-10-01'),'rv']=1.e4
    c=execute(True)
    assert b['energy'][:-2]==c['energy'][:-2]
    assert b['pairs'][:-108]==c['pairs'][:-108]
    assert b['pairs'][-108:]!=c['pairs'][-108:]
    d=execute(True,panel.loc[panel.date<pd.Timestamp('2016-01-01')])
    assert c==d


def test_gate():
    a=[dict(branch=k,active=int(j>0)) for k,yr in m.cache621.ENDS.items() for j in range(len(m.blocks(yr)))]
    assert m.sufficient(a)
    for idx in [1,4,17]:
        b=[dict(x) for x in a]
        b[idx]['active']=0
        assert not m.sufficient(b)
