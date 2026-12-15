import io
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue709 as proj, screen709 as run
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
    z=np.ones((50,17,14))
    v=np.tile(np.arange(50).astype('datetime64[D]')[:,None],(1,17))
    d=v[:,0]-1
    base={k:np.ones((8,17)) for k in proj.PARENTS}
    names=list(range(17))
    for n in (0,21,50):
        out=run.outputs()
        y=np.ones((n,17))
        y[:,1]=0.
        archive=proj.prepare({},names,d[:n],v[:n],y,z[:n],y+1,z[:8],out)
        pred=proj.issue({},names,archive,d[-1]+2,z[:8],base,out)
        for val in pred.values():
            np.testing.assert_array_equal(val,base['XP'])
        assert out['support'][1]['pairs']==n
        assert not any(a['identified'] for a in out['params'])


def test_late():
    z=np.ones((50,17,14))
    v=np.tile(np.arange(50).astype('datetime64[D]')[:,None],(1,17))
    y=np.ones_like(v,dtype=float)
    a=proj.prepare({},list(range(17)),v[:,0]-1,v,y,z,y,z,{**run.outputs()})
    with pytest.raises(ValueError,match='maturity'):
        proj.solver.history(a,v[-1,0])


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
    slots=rng.normal(size=(len(d),17,51))
    slots[rng.random(size=slots.shape)<.1]=np.nan
    slots=run.queue636.mask(d,names,panel,slots)
    run.branch(tag,yr,panel,d,slots,data,out,io.BytesIO(),True)
    result={k:pd.DataFrame(v) for k,v in out.items()}
    assert len(result['ledger'])==23*3*len(run.blocks(yr))
    assert len(run.decision(result))==9
    assert len(result['params'])==54*len(run.blocks(yr))
    assert len(result['centers'])==51*len(run.blocks(yr))
    t=np.datetime64(str(yr)+'-02-01')
    ix=d<t
    initial=proj.features(panel,d,slots,names,d[d<=t])
    slots[~ix]=np.nan
    for ds,ys in [(d,slots),(d[ix],slots[ix])]:
        alt=proj.features(panel[panel.date<t],ds,ys,names,d[d<=t])
        np.testing.assert_array_equal(initial,alt)
