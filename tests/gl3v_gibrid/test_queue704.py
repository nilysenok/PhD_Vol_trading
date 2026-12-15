import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue704 as proj, screen704 as run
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



def test_margins():
    x=np.arange(128)
    y=x%9
    y[0]=4.
    v=proj.moments(y,np.ones(128),np.ones(128))
    assert tuple(v[0])==(1.,0.,4.,0.,4.) and v[9,0]==1
    for z in [v,v[y<=4],v[y>4],v[:0]]:
        proj.verify_mass(z.sum(0))
    parent=v.mean(0)
    leaves=np.stack([v[x%8==j].sum(0)+22/8*parent for j in range(8)])
    np.testing.assert_allclose(leaves.sum(0),v.sum(0)+22*parent)
    np.testing.assert_allclose(leaves[::2].sum(0),v[::2].sum(0)+11*parent)
    for row in leaves:
        proj.verify_mass(row)


def test_donors():
    days=np.arange(50).astype('datetime64[D]')
    dates=np.tile(days[:,None],(1,17))
    c=np.ones((50,17,8),dtype='u1')
    y=np.ones(dates.shape)
    y[::5,0]=8.
    def go():
        return list(proj.audit(dates,y,np.ones_like(y),c,np.ones_like(y),c,list(range(17))))
    a=go()
    assert a[0]['active']==0 and a[1]['active']==1 and a[0]['parent_n1']==0
    assert a[0]['n1']==10 and a[0]['reliable']==0
    y[:2,1]=6.
    assert go()[0]['active']==1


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
    rng=np.random.default_rng(23)
    data={}
    for b in run.blocks(yr):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data['full',h,str(b)]={'XP':np.exp(.2*rng.normal(size=(sum(days),17)))}
    a=pd.DataFrame(run.branch('full',yr,panel,data))
    a['branch']='full' if yr==2016 else 'T2019'
    assert len(a)==51*len(run.blocks(yr))
    a['active']=1
    a.loc[a.block=='2015Q1','active']=0
    if yr==2018:
        a.loc[a.block.isin(['2015Q2','2015Q3']),'active']=0
    assert sum(r['passed'] for r in proj.decisions(a))==3
    a.loc[(a.block=='2015Q4')&(a.h==5)&(a.ticker==names[0]),'active']=0
    assert sum(r['passed'] for r in proj.decisions(a))==2
