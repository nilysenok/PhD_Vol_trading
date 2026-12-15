import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue636 as g, queue642 as proj, screen642 as run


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
    raw = np.random.default_rng(636).normal(size=(len(d),17,51))
    raw[:80,5,:10] = np.nan
    return names,panel,d,g.mask(d,names,panel,raw)


def test_bars():
    axis = np.arange(3).astype('datetime64[D]')
    dates = pd.date_range('1970-01-02 10:00',periods=52,freq='10min')
    bars = pd.DataFrame(dict(timestamp=dates,open=10.,close=9.))
    a = g.matrix(axis,bars)
    np.testing.assert_array_equal(a[1],np.log(.9))
    assert np.isnan(a[[0,2]]).all()
    with pytest.raises(ValueError):
        g.matrix(axis,pd.concat([bars,bars]))


def test_pairs():
    z = np.full((5,17,51),np.nan)
    z[:,1:10,0] = 1.
    z[:3,1:10,1] = 0.
    z[1,1:10,1] = 1.
    z[2,1:10,1] = -1.
    z[3,9:,1] = 1.
    z[4,1:10,1] = 0.
    z[4,1:10,0] = 0.
    t = proj.measure(z)
    np.testing.assert_array_equal(proj.labels(t)[:,0,:3],
        [[1,0,0],[0,1,0],[0,0,1],[2,2,2],[0,0,0]])
    assert not t[:3,0,5:8].any()
    z[:,0,:] = 800.
    np.testing.assert_array_equal(proj.measure(z)[:,0],t[:,0])


def test_transitions():
    trans = proj.transition()
    assert trans[23,0]==24 and trans[24,0]==24 and trans[22,0]==22
    assert trans[0,0]==1 and trans[1,2]==23 and trans[23,1]==0
    prob = np.broadcast_to(np.array([.7,.2,.1]),(17,25,3))
    for h in run.f.H:
        np.testing.assert_allclose(proj.renew(prob,h),prob)
    t = np.zeros_like(prob)
    t[:,:,0] = 1
    t[:,1] = [0.,1.,0.]
    assert proj.renew(t,1)[0,0,1]==1.
    assert proj.renew(t,2)[0,0,1]==0.
    assert proj.renew(t,3)[0,0,1]==1.


def test_axes():
    names,panel,d,raw = build()
    present = run.axes(panel,names,d)
    assert not present[168,2]
    all_days = proj.clocks(d,raw,present)
    x,u = proj.signals(all_days,d)
    assert u[169,2]==d[167]
    assert x[d.searchsorted(g.BREAK)+1,0,8]==23
    assert not x[0,:,:8].any() and np.all(x[0,:,8:]==24)
    for n in [1,6,40,169,len(d)]:
        k = n-1
        future = raw.copy()
        future[k:] = 0.
        for arr,axis in [(future,d),(raw[:k],d[:k])]:
            test,b = proj.signals(proj.clocks(axis,arr,present[:len(axis)]),d[:n])
            np.testing.assert_array_equal(test,x[:n])
            np.testing.assert_array_equal(b,u[:n])
    y,v = run.p.labels(panel,d,names,22)
    proj.outcomes(all_days,d,v,22)
    v[0,2]=d[1]
    with pytest.raises(ValueError,match='horizon'):
        proj.outcomes(all_days,d,v,22)


def test_maturity():
    names,panel,d,raw = build()
    k = 240
    clock = proj.clocks(d,raw,run.axes(panel,names,d))
    history = proj.clocks(d[:k],raw[:k],run.axes(panel,names,d)[:k])
    x,_ = proj.signals(clock,d[k:])
    f = np.ones(x.shape[:2])
    base = dict.fromkeys(g.PARENTS,f)
    with pytest.raises(ValueError,match='clock'):
        proj.apply(clock,[],d[k],x,base,5)
    for u in proj.apply(history,[],d[k],x,base,5)[0].values():
        np.testing.assert_array_equal(u,f)
    y,v = run.p.labels(panel,d[:k],names,5)
    j = proj.outcomes(clock,d[:k],v,5)
    sample = proj.train(names,d[:k],y,v,j,np.ones_like(y))
    with pytest.raises(ValueError,match='maturity'):
        proj.apply(history,[sample],d[k],x,base,5)
    y[v>=d[k]]=np.nan
    kept = proj.train(names,d[:k],y,v,j,np.ones_like(y))
    pred,prob,_ = proj.apply(history,[kept],d[k],x,base,5)
    x[10:]=0.
    future = f.copy()
    future[10:]=45.
    after,tail,_ = proj.apply(history,[kept],d[k],x,dict.fromkeys(g.PARENTS,future),5)
    for key in proj.MODELS:
        np.testing.assert_array_equal(pred[key][:10],after[key][:10])
        np.testing.assert_array_equal(prob[key][1][:10],tail[key][1][:10])
    np.testing.assert_array_equal(prob['FR'][1][:,:,2],prob['FU'][1][:,:,2])


def test_prior():
    n = np.zeros((17,25,3))
    pi = np.tile([.1,.4,.5],(17,1))
    n[0,0,1] = 22.
    t = proj.smooth(n,pi)
    np.testing.assert_allclose(t[0,0],[.05,.7,.25])
    np.testing.assert_allclose(t[0,1],pi[0])
    count,own,peer = proj.intensity(np.array([1]),np.array([0]),np.array([2.]))
    assert peer[1,0]==1. and own[1,0]==24./23.
    assert own[0,0]>1. and count[0,0]==0.


def test_branch():
    names,panel,axis,raw = build()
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
    run.branch('full',2016,panel,axis,raw,symbols,out,buf,io.BytesIO(),io.BytesIO())
    assert len(out['ledger'])==345
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in proj.CHANNELS:
        assert (ledger.ne(ledger[k+'R'],axis=0).sum(axis=1)==22).any()
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==36 and sum(r['active'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,np.full_like(raw,np.nan))
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
