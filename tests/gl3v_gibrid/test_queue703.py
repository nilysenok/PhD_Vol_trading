import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue703 as proj, screen703 as run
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
    x=np.ones(22)
    x[:3]=4.,2.,1.
    p=np.array([2.,4.,8.,9.]+[1.]*12)
    flags,bands=proj.features(np.ones(23),x,p)
    assert flags==[False,False,False,True,False,False]
    assert bands==[False,True,False,False,True]
    assert proj.features(np.ones(23),x,p[:-1]) is None
    x[2:]=0.
    assert proj.features(np.ones(23),x,p) is None


def test_window():
    names,p,d=fixture()
    name='T09'
    state=proj.data(p,names)
    s=d[[65,66]]
    q,c,b=proj.query(state,names,name,s,np.ones((2,3)))
    assert not c[0].any() and c[1,:,0].all()
    changed=p.copy()
    changed.loc[(changed.ticker==name)&(changed.date==d[0]),'rv']=0.
    state2=proj.data(changed,names)
    assert state2[0][name][2][44]!=state[0][name][2][44]
    assert state2[0][name][2][45]==state[0][name][2][45]
    assert proj.query(state2,names,name,s,np.ones((2,3)))[1][1,:,0].all()
    changed.loc[(changed.ticker==name)&(changed.date<d[22]),'rv']=0.
    assert not proj.query(proj.data(changed,names),names,name,s,np.ones((2,3)))[1][1].any()
    gap=p[~((p.ticker=='T05')&(p.date==d[65]))]
    assert not proj.query(proj.data(gap,names),names,name,s,np.ones((2,3)))[1][1].any()
    assert np.isnan(state[0]['IRAO'][1][d==np.datetime64('2015-01-20')]).all()
    assert not state[0]['T03'][1][172]


def test_asof():
    names,p,d=fixture()
    t=d[331]
    mutated=p.copy()
    mutated.loc[mutated.date>=t,'rv']=999.
    def get(q):
        return proj.query(proj.data(q,names),names,'T07',d[331:332],np.ones((1,3)))
    for q in (mutated,p[p.date<t]):
        for a,b in zip(get(p),get(q)):
            np.testing.assert_array_equal(a,b)


def test_one_fact():
    names,p,d=fixture()
    days=d[300:356]
    v,y=calendar(p,names,days,d[361],True)
    q,c,b=proj.query(proj.data(p,names),names,names[0],days,np.ones((len(days),3)))
    a=proj.check_triples(days,v[:,0],q,c,y[:,0])
    assert a['n']==len(days)-21
    q[0,2]+=1.
    with pytest.raises(ValueError):
        proj.check_triples(days,v[:,0],q,c,y[:,0])


def test_ols():
    rng=np.random.default_rng(4)
    rows=[]
    for i in range(6):
        x=rng.lognormal(size=90)
        d=np.rec.fromarrays([x,x>4,rng.integers(0,2,len(x)),np.arange(len(x))],
                            names=['R','event','P','date'])
        rows.append((i,d))
    val=proj.contrast(rows,'P','p')
    f=np.stack([r['P'] for _,r in rows]).ravel()
    target=np.stack([r['event'] for _,r in rows]).ravel().astype(float)
    mat=np.column_stack([np.repeat(np.eye(6),90,axis=0),f])
    assert val['delta']==pytest.approx(np.linalg.lstsq(mat,target,rcond=None)[0][-1])
    for _,r in rows:
        r['P'][:]=1
    assert np.isnan(proj.contrast(rows,'P','c')['delta'])


@pytest.mark.parametrize('yr',[2016,2018])
def test_flow(yr):
    names,panel,d=fixture(yr)
    rng=np.random.default_rng(23)
    data={}
    for b in run.blocks(yr):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data['full',h,str(b)]={'XP':np.exp(.2*rng.normal(size=(sum(days),17)))}
    def execute(release):
        out=run.outputs()
        run.branch('full',yr,panel,data,out,release)
        return out
    a=execute(False)
    b=execute(True)
    assert not a['counts'] and a['coverage']==b['coverage']
    assert len(b['annual'])==3*(yr-2014)
    assert len(b['contrasts'])==54*(yr-2014)
    panel.loc[panel.date==d[-1],'rv']=11.
    assert a['coverage']==execute(False)['coverage']
