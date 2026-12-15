import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue716 as proj, screen716 as run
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



def test_grid():
    def bits(a,b):
        return (a>b,b>a,a>2*b,b>2*a,a>4*b,b>4*a)
    for i in range(10):
        assert proj.categories(-1,i)=={bits(k,i) for k in range(50)}
        assert proj.categories(i,-1)=={bits(i,k) for k in range(50)}
    assert proj.categories(-1,-1)=={bits(i,k) for i in range(15) for k in range(15)}
    assert len(proj.categories(0,-1))==2
    assert len(proj.categories(1,-1))==5
    assert bits(1,3) not in proj.categories(-1,1)


def test_ties():
    p=np.array([1]*8+[10]*8)
    q=p[::-1]
    result=proj.encode(q[None],p[None])[0]
    assert int(result[0])==1<<63
    assert proj.lookup(result[0])==[8,8,8]
    a=np.full(16,3)
    b=a.copy()
    b[0]=-1
    assert proj.lookup(proj.possibilities(a,b))[2]==1
    b[1]=-1
    assert proj.lookup(proj.possibilities(a,b))[2]==9
    assert proj.lookup(proj.possibilities(a,a))==[1,1,1]


def test_common():
    p=np.array([1]*8+[4]*8)
    q=p[::-1].copy()
    p[3]=-1
    q[12]=-2
    expected=set()
    for i in range(18):
        for j in range(18):
            a=p.copy()
            b=q.copy()
            a[3]=i
            b[12]=j
            expected.add(int(proj.encode(b[None],a[None])[0][0]))
    assert proj.possibilities(q,p)==sum(expected)
    reverse=proj.possibilities(p,q)
    def swap(k):
        return ((k&42)>>1)|((k&21)<<1)
    assert reverse==sum(1<<swap(v.bit_length()-1) for v in expected)
    for mask in expected:
        assert proj.lookup(mask)[2] in [1,8]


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
    assert all(r['dlo']==r['elo'] and r['dhi']==r['ehi'] for r in b if r['channel']=='A')
    assert all(r['dlo'] is None or r['dlo']<=r['dhi'] for r in b)
    assert all(r['pairs']==0 for r in b if r['block']=='2015Q1')
