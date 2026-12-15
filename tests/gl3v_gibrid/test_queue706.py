import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue706 as proj, screen706 as run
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



def test_shifts():
    c=np.ones((10,17,8),dtype='u1')
    c[0,0]=0
    xp=np.ones(c.shape[:2])
    fit={i:{k:np.full((8 if k=='J' else 1 if k=='0' else 2,3),v)
            for k in '0ZCPMBLDJ'} for i,v in enumerate([.25,.5])}
    pred=proj.predict(fit,c,xp)
    assert len(pred)==48
    for m in pred.values():
        np.testing.assert_array_equal(m[0,0],1.)
        np.testing.assert_array_equal(m[:,2:],1.)
    np.testing.assert_array_equal(pred['NCPM'],xp)
    assert pred['GCPM'][1,0]==.75/1.125
    for row in proj.interaction(xp,dict(XP=xp,**pred)):
        if row['mode']=='N':
            assert row['total']==0. and row['cross']>0.
    assert all((v==1.).all() for v in proj.predict({},c,xp).values())


def test_cross():
    rng=np.random.default_rng(706)
    y,x,h,d,e=rng.lognormal(size=(5,300,17))
    pred=dict(XP=x,NI=x/d,GI=x/e)
    for k in proj.old.CHANNELS.values():
        pred.update({k:h,'N'+k:h/d,'G'+k:h/e})
    assert len(list(proj.interaction(y,pred)))==6
    pred['NCP0'][0,0]*=2.
    with pytest.raises(AssertionError):
        list(proj.interaction(y,pred))


def test_support():
    assert [len(set(proj.controls(k))) for k in 'SVA']==[24,30,50]
    for k,r in proj.CHANNELS.items():
        assert r not in proj.controls(k)
        assert not set(proj.controls(k))-set(proj.MODELS)-set(proj.PARENTS)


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
    tag='full' if yr==2016 else 'T2019'
    data={}
    for b in run.blocks(yr):
        days=(d>=np.datetime64(b.start_time,'D'))&(d<=np.datetime64(b.end_time,'D'))
        for h in run.prev.H:
            data[tag,h,str(b)]={r:np.exp(.2*rng.normal(size=(sum(days),17))) for r in proj.PARENTS}
    out=run.outputs()
    run.branch(tag,yr,panel,data,out,io.BytesIO(),True)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    assert len(result['ledger'])==53*3*len(run.blocks(yr))
    assert len(run.decision(result))==9
    assert len(result['interaction'])==18*len(run.blocks(yr))
    assert len(result['normalization'])==51*len(run.blocks(yr))
    assert len(result['mass'])==153
    assert len(result['cells'])==result['support'].ready.sum()*23
    t=np.datetime64(str(yr)+'-02-01')
    state=run.queue703.data(panel,names)
    def single(a):
        return run.queue703.query(a,names,names[0],np.array([t]),np.ones((1,3)))
    for alt in (panel[panel.date<t],panel.assign(rv=np.where(panel.date<t,panel.rv,0.))):
        for a,b in zip(single(state),single(run.queue703.data(alt,names))):
            np.testing.assert_array_equal(a,b)
