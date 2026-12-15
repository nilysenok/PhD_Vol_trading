import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue718 as proj, screen718 as run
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



def test_boundaries():
    p=np.array([0,2,3,4,0,1,4,1,2,0,8,7,10,12,-2,7])
    q=np.array([4,8,8,17,0,16,16,17,9,40,9,7,3,0,5,-1])
    h=np.full(16,8)
    r=np.full(16,4)
    r[[0,1,10,12]]=10
    r[[2,13]]=1
    a=proj.marks(r,h,p,q)
    assert list(a[:,0])==[1,2,2,2,0,2,2,2,2,2,3,0,0,0,4,4]
    assert list(a[:,1])==[1,0,0,2,0,1,0,2,1,1+1,0,0,0,0,4,4]
    assert list(a[:,2])==[1,1,2,3,0,3,3,3,3,3,0,0,2,1,4,4]
    np.testing.assert_array_equal(proj.marks(r[::-1],h[::-1],p[::-1],q[::-1]),a[::-1])
    h[12:]=0
    assert (proj.marks(r,h,p,q)[:12,2]==0).all()


def test_single():
    p=np.ones(16,int)
    q=p.copy()
    q[0]=10
    a=proj.marks(p,p*2,p,q)
    assert a[:,2].sum()==0 and a[0,1]==2
    q[1]=0
    assert (proj.marks(p,p*2,p,q)[:2,2]==3).all()
    q[1]=-1
    assert proj.marks(p,p*2,p,q)[0,2]==0


def test_counts():
    c=np.array([[8,4,0,0,4],[8,0,8,0,0],[0,0,0,0,16]])
    a=proj.contrast(np.arange(3),c)
    assert (a['d'],a['e'],a['bound'])==(.75,.25,.25)
    assert proj.contrast(np.zeros(3,int),c)['d'] is None
    with pytest.raises(ValueError):
        proj.contrast(np.arange(3),c+1)


def test_dates():
    raw=np.full((99,17),30)
    raw[3,0]=-1
    raw[6,0]=-2
    axis=np.datetime64('2015-01-01')+np.arange(99)
    v=np.full((1,17),np.datetime64('NaT','D'))
    v[0,0]=axis[7]
    s=axis[[1]]
    assert proj.prior_dates(raw,axis,s,v,5)[0,0]==axis[6]
    with pytest.raises(ValueError):
        proj.prior_dates(raw,axis,s,v,1)
    v[0,0]=axis[2]
    assert proj.prior_dates(raw,axis,s,v,1)[0,0]==s[0]
    k=np.array([55])
    x=run.queue711.before(raw,k)[1][:,0]
    raw[:,0]=30
    raw[55:]=0
    for part in (raw,raw[:55]):
        np.testing.assert_array_equal(run.queue711.before(part,k)[1][:,0],x)


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    tag='full' if yr==2016 else 'T2019'
    a,b,c=run.branch(tag,yr,panel)
    assert len(a)*3==len(b)
    assert len(c)==153*len(run.blocks(yr))
    assert all(r['pairs']==r['full']+r['partial'] for r in a)
    assert all(r['b2']==r['b3']==0 for r in a)
    assert all(r['pairs']==r['n0']+r['n1']+r['n2'] for r in b)
    assert all(r['d'] is None or abs(r['d'])<=2 for r in b)
    assert all(r['pairs']==0 for r in b if r['block']=='2015Q1')
