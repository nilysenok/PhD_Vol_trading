import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue711 as proj, screen711 as run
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
    from itertools import product
    h=np.full(16,8)
    for n in range(4):
        for remaining in (4,2,8,1,16,17):
            q=np.r_[np.full(n,-1),np.full(16-n,remaining)]
            answers=[]
            for fill in product([0,2,4,5,8,9,16,17],repeat=n):
                v=q.copy()
                v[:n]=fill
                answers.append([(v>4).sum()>=8,(v>16).any(),(v>8).any() and (v<2).any()])
            out=np.where(np.all(answers,0),1,np.where(np.any(answers,0),2,0))
            np.testing.assert_equal(proj.classify(q,h),np.r_[n,out])
    assert proj.classify(np.r_[-1,np.full(15,4)],h)[-1]==0
    assert proj.classify(np.full(16,4),h*0).tolist()==[16,2,2,2]


def test_own():
    a=np.full((50,17),30)
    a[6,1]=-1
    a[7,2]=-2
    a[:23,3]=0
    k=np.arange(20,40)
    m,x=proj.before(a,k)
    assert m[3,0]==60 and m[3,1]==0 and m[3,2]==0 and m[3,3]==0
    assert m[4,1]==60
    a[:,0]=np.arange(50)
    b,y=proj.before(a,k)
    assert b[3,0]==21
    np.testing.assert_array_equal(x[:,0],y[:,0])
    a[25:]=100
    for data in (a[:25],a):
        for obs,ref in zip(proj.before(data,k[:6]),(b[:6],y[:6])):
            np.testing.assert_array_equal(obs,ref)


def test_frequency():
    a=np.array([[0,0],[1,1],[0,1],[1,2]],'u1')
    b=np.array([[0,0],[1,2],[0,1],[1,0]],'u1')
    f=proj.frequency(a,b,np.arange(4))
    assert (f['lower'],f['upper'],f['sign'])==(.5,1.,1)
    assert f['partial']==2 and f['resolved']==1
    assert proj.frequency(a[:1],b[:1],[0])['sign'] is None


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
    raw=proj.quantized(panel,d,names)
    assert raw[d==np.datetime64('2015-01-20'),0].item()==-2
    a,b,c=run.branch(tag,yr,panel)
    assert len(a)==17*(yr-2014)
    assert len(c)==2*len(b)==306*len(run.blocks(yr))
    assert all(r['pairs']==0 for r in b if r['block']=='2015Q1')
    assert all(r['z0']+r['z1']+r['z2']==r['pairs'] for r in b)
    assert all(r['active'] for r in c if r['block']==str(yr) and r['channel']=='S')
