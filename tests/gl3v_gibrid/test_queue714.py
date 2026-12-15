import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue714 as proj, screen714 as run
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



def test_overlap():
    raw=np.tile(np.arange(1,71)[:,None],(1,17))
    raw[40,0]=-1
    raw[33,1]=-2
    raw[:22,2]=0
    k=np.array([44,45,46,60])
    h,x,s=proj.measure(raw,k)
    assert h[0,4].tolist()==[65,0]
    assert h[1,4].tolist()==[67,23]
    assert h[1,0,1]==0 and h[1,1,0]==0 and h[1,1,1]==23 and h[1,2,1]==0
    geo,dist=proj.geometry(h,s)
    assert geo[-1,0,2]==0 and geo[-1,4,2]==1
    assert np.all(dist<=16)
    raw[:,4]*=10
    other=proj.measure(raw,k)
    np.testing.assert_array_equal(x[:,4],other[1][:,4])
    from models_v2.gl3v.gibrid.queue711 import labels
    v=np.full((4,17),np.datetime64('2015-03-05'))
    axis=np.datetime64('2015-01-01')+np.arange(70)
    for i in (0,1):
        a=labels(raw,axis,h[:,:,i],v)
        raw[:,4]*=10
        b=labels(raw,axis,other[0][:,:,i],v)
        np.testing.assert_array_equal(a[:,4],b[:,4])


def test_cross():
    rng=np.random.default_rng(42)
    for n in (0,1,4,22,1000):
        u=rng.integers(0,3,size=(n,4))
        r=proj.moments(u)
        a=u[(u<2).all(1)]
        assert r['n']==len(a)==sum(r['f'+str(i)] for i in range(16))
        if not len(a):
            assert r['gap'] is None
            continue
        x,y,z,t=a.T
        for key,b,c in [('11',x,z),('12',x,t),('21',y,z),('22',y,t)]:
            v=(b-b.mean())@(c-c.mean())/len(b)
            assert abs(v-r['c'+key])<1.e-12
            fitted=np.array([c[b==j].mean() for j in b])
            assert abs(c.var()-np.mean((fitted-c)**2)-r['g'+key])<1.e-12
    a=proj.moments(np.array([[0,1,0,1],[1,0,1,0]]))
    assert a['diag']==.25 and a['cross']==-.25 and a['gap']==.5
    b=proj.moments(np.zeros((5,4),int))
    assert b['g11']==0 and b['gap']==0


def test_trim():
    a=np.random.default_rng(32).integers(0,100,size=(75,17))
    saved=proj.measure(a,np.arange(35,67))
    a[66:]=50
    for part in (a,a[:66]):
        for left,right in zip(proj.measure(part,np.arange(35,67)),saved):
            np.testing.assert_array_equal(left,right)


def test_cut():
    names,p,d=fixture()
    s=d[191:268]
    cut=d[263]
    s=s[s<cut]
    v,y=calendar(p,names,s,cut,True)
    assert v[-23,0,2]==d[262] and np.isnat(v[-22,0,2])
    assert np.isnat(v[-1]).all()
    assert np.any(v[:,0,2].astype('datetime64[M]')>s.astype('datetime64[M]'))
    for part in [p[p.date<cut],p.assign(rv=np.where(p.date<cut,p.rv,15.))]:
        for a,b in zip(calendar(part,names,s,cut,True),(v,y)):
            np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    tag='full' if yr==2016 else 'T2019'
    raw=run.queue711.quantized(panel,d,names)
    assert raw[d==np.datetime64('2015-01-20'),0].item()==-2
    a,b,c=run.branch(tag,yr,panel)
    assert len(a)==17*(yr-2014)
    assert len(c)==153*len(run.blocks(yr))
    assert len(b)==len(c)+153*(yr-2014)
    assert all(r['pairs']==0 for r in b if r['block']=='2015Q1')
    assert all(r['n']<=min(r['n11'],r['n22']) for r in b)
    assert all(r['active'] for r in c if r['block']==str(yr) and r['channel']=='S')
