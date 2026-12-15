import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pool655 as pool, queue655 as proj, screen655 as run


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


def build():
    names,panel,d = fixture()
    rv = panel.pivot(index='date',columns='ticker',values='rv')[names].to_numpy(float)
    jump=panel.pivot(index='date',columns='ticker',values='jump')[names].to_numpy(float)
    return names,panel,d,np.stack([rv,jump],axis=2)


def test_empty():
    prior=pool.PRIOR
    np.testing.assert_array_equal(pool.smooth(prior,np.zeros(4)),prior)
    zero=pool.smooth(prior,np.array([25.,0.,0.,0.]))
    assert zero[0]<prior[0] and zero[1]==prior[1]
    full=pool.smooth(prior,np.array([25.,25.,1.,0.]))
    assert full[0]>prior[0] and full[1]<prior[1]
    with pytest.raises(ValueError):
        pool.smooth(prior,np.array([25.,25.,0.,0.]))


def test_all_same():
    names,panel,d,raw=build()
    days=np.repeat(d[100:150],17)
    ids=np.tile(np.arange(17),50)
    state=np.zeros(len(ids),int)
    event=ids%2
    parts=np.stack([np.ones(len(ids)),event,event*.3,ids*.2],axis=1)
    data=days,days+1,ids,state,state,parts
    local,donor,root,model=pool.hierarchy(data)
    np.testing.assert_allclose(donor[:,0,0],50.)
    np.testing.assert_allclose(local[:,0,0],50.)
    np.testing.assert_allclose(pool.steps(model,ids,state,state),0.,atol=1.e-12)
    restricted=tuple(x[ids!=1] for x in data)
    np.testing.assert_allclose(pool.hierarchy(restricted)[1][1],donor[1])
    duplicated=tuple(np.repeat(x,2,axis=0) for x in data)
    np.testing.assert_allclose(pool.hierarchy(duplicated)[1],donor)
    assert not list(proj.check(*proj.training([data],d[200])))[0][1]
    parts[:,1:3]=0.
    assert proj.training([data],d[200])[2]['minPos']==0
    with pytest.raises(ValueError,match='maturity'):
        proj.training([data],days[-1]+1)


def test_same_prefix():
    names,panel,d,raw=build()
    days=d[150:274]
    xp=np.ones((len(days),17))
    z,stamp=proj.extract(d,raw,days,xp)
    assert (z[19]==-1).all()
    assert (z[23]==-1).all()
    future=raw.copy()
    future[192:]=0.
    partial=proj.extract(d,future,days,xp)[0]
    np.testing.assert_array_equal(z[:43],partial[:43])
    y,v=run.p.labels(panel,days,names,1)
    sample=proj.sample(names,days,z,y,v,xp,d,raw)
    assert (sample[1]>sample[0]).all()
    assert (sample[-1][:,2]+sample[-1][:,3]==0.).any()
    assert (stamp<days).all()
    base=dict.fromkeys(proj.PARENTS,xp)
    pred=proj.issue(names,[],days[0],z,base)[0]
    for v in pred.values():
        np.testing.assert_array_equal(v,xp)


def test_branch():
    names,panel,axis,raw = build()
    raw[::3,:,1]=np.where(np.isfinite(raw[::3,:,0]),0.,np.nan)
    panel=panel.copy()
    panel.loc[panel.date.isin(axis[::3]),'jump']=0.
    symbols = {}
    rng = np.random.default_rng(621)
    for block in run.blocks(2016):
        cut,end = np.datetime64(block.start_time,'D'),np.datetime64(block.end_time,'D')
        dates = axis[(axis>=cut)&(axis<=end)]
        for h in run.f.H:
            xp = np.exp(rng.normal(0.,.1,(len(dates),17)))
            b = rng.normal(0.,.2,xp.shape)
            symbols['full',h,str(block)] = dict(B=xp*.94,XP=xp,T=xp*np.exp(b),
                P=xp*np.exp(.5*b),OR=xp*np.exp(.4*b))
    out,buf = defaultdict(list),io.BytesIO()
    run.branch('full',2016,panel,axis,raw,symbols,out,buf,io.BytesIO())
    assert len(out['ledger'])==345
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in proj.CHANNELS:
        assert (ledger[k+'R']!=ledger['XP']).any()
    assert len(out['params'])==15*17*5
    rows = run.timed_support('full',2016,panel,axis,raw,symbols)
    assert len(rows)==36 and sum(r['active'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,np.full_like(raw,np.nan),symbols)
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
