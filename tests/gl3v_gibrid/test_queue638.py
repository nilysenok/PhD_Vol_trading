import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue638 as g, screen638 as run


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
    raw = np.random.default_rng(638).normal(size=(len(d),17,51))
    raw[:80,5,:10] = np.nan
    value = np.random.default_rng(116).uniform(1.,10.,size=raw.shape)
    raw = np.stack((raw,value),axis=3)
    return names,panel,d,g.mask(d,names,panel,raw)


def test_axes():
    names,panel,d,raw = build()
    days = d[160:260]
    x,stamp,stats = g.signals(d,raw,days)
    np.testing.assert_array_equal(stamp[:,0],d[159:259])
    assert not x[stamp[:,0]==g.BREAK,:,2].any()
    assert x[stamp[:,0]==d[168],2,2].item()==0
    for n in [1,6,40,63,len(days)]:
        k = d.searchsorted(days[n-1])
        future = raw.copy()
        future[k:] = 0.
        for arr,axis in [(future,d),(raw[:k],d[:k])]:
            test,b,_ = g.signals(axis,arr,days[:n])
            np.testing.assert_array_equal(test,x[:n])
            np.testing.assert_array_equal(b,stamp[:n])
    missing = g.signals(d,raw,d[:1])[0]
    assert (missing[:,:,1]==-1).all()
    assert not np.delete(missing,1,axis=2).any()


def test_bars():
    axis = np.arange(3).astype('datetime64[D]')
    dates = pd.date_range('1970-01-02 10:00',periods=52,freq='10min')
    bars = pd.DataFrame(dict(timestamp=dates,open=10.,close=9.,volume=3.))
    a = g.matrix(axis,bars)
    np.testing.assert_array_equal(a[1,:,0],np.log(.9))
    np.testing.assert_array_equal(a[1,:,1],27.)
    assert np.isnan(a[[0,2]]).all()
    with pytest.raises(ValueError):
        g.matrix(axis,pd.concat([bars,bars]))


def test_history():
    raw = np.ones((30,17,51,2))
    raw[11,:,:,0] = 100.
    raw[:12,3,7,1] = 0.
    a,b = g.typical(raw,np.array([-1,0,10,11,12,22,23]))
    assert not a[:3].any()
    assert a[3,0,1]==1 and a[4,0,1]==111./12.
    assert b[5,3,7]==0 and b[6,3,7]==1
    assert a[3,3,7]==0.
    assert g.scaled(np.array([0.]),np.array([5.]))[0]==-1


def test_examples():
    raw = np.ones((24,17,51,2))
    raw[-1,:,:,0] = 0.
    raw[-1,:,13,0] = 3.
    raw[-1,0,13,1] = 3.
    raw[-1,0,14,1] = 3.
    raw[:-1,:,38,0] = 3.
    x,stats = g.features(raw,np.array([23]))
    assert x[0,0,0]==16 and x[0,0,1]==13 and x[0,0,2]==1
    np.testing.assert_allclose(x[0,0,5:],[.5,0.,0.,-.25,-.25,0.,.125,.125,.25])
    raw[:,0,:,1] *= 100.
    np.testing.assert_allclose(g.features(raw,np.array([23]))[0],x,atol=1.e-14)
    raw[:-1,1:10,38,1] = 0.
    x,stats = g.features(raw,np.array([23]))
    assert x[0,0,0]==7 and x[0,0,1]==13 and not x[0,0,2]
    assert not x[0,0,5:].any()
    assert stats['short']>0


def test_maturity():
    names,panel,d,raw = build()
    x = g.signals(d,raw,d)[0]
    f = np.ones(x.shape[:2])
    base = dict.fromkeys(g.PARENTS,f)
    sample = g.train(names,d,x,f*.8,np.tile(d[:,None]+1,(1,17)),base)
    with pytest.raises(ValueError,match='maturity'):
        g.apply([sample],d[-1]+1,x,base)
    for u in g.apply([],d[-1]+2,x,base)[0].values():
        np.testing.assert_array_equal(u,f)
    for u in g.apply([sample],d[-1]+2,x*0.,base)[0].values():
        np.testing.assert_array_equal(u,f)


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
    run.branch('full',2016,panel,axis,raw,symbols,out,buf,io.BytesIO())
    assert len(out['ledger'])==315
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in g.CHANNELS:
        assert (ledger.ne(ledger[k+'R'],axis=0).sum(axis=1)==20).any()
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==12 and sum(r['active'] for r in rows)==9
    empty = run.timed_support('full',2016,panel,axis,raw*0.)
    assert not any(r['active'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
