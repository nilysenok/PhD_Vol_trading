import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue637 as g, screen637 as run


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
    raw = np.random.default_rng(637).normal(size=(len(d),17,51))
    raw[:80,5,:10] = np.nan
    return names,panel,d,g.mask(d,names,panel,raw)


def test_axes():
    names,panel,d,raw = build()
    days = d[160:260]
    x,stamp = g.signals(d,raw,days)
    np.testing.assert_array_equal(stamp,d[159:259])
    assert not x[stamp==g.BREAK,:,2].any()
    assert x[stamp==d[168],2,2].item()==0
    for n in [1,6,40,63,len(days)]:
        k = d.searchsorted(days[n-1])
        future = raw.copy()
        future[k:] = 0.
        for arr,axis in [(future,d),(raw[:k],d[:k])]:
            test,b = g.signals(axis,arr,days[:n])
            np.testing.assert_array_equal(test,x[:n])
            np.testing.assert_array_equal(b,stamp[:n])
    missing = g.signals(d,raw,d[:1])[0]
    assert (missing[:,:,1]==-1).all()
    assert not np.delete(missing,1,axis=2).any()


def test_bars():
    axis = np.arange(3).astype('datetime64[D]')
    dates = pd.date_range('1970-01-02 10:00',periods=52,freq='10min')
    bars = pd.DataFrame(dict(timestamp=dates,open=10.,close=9.))
    a = g.matrix(axis,bars)
    np.testing.assert_array_equal(a[1],np.log(.9))
    assert np.isnan(a[[0,2]]).all()
    with pytest.raises(ValueError):
        g.matrix(axis,pd.concat([bars,bars]))


def test_peak():
    z = build()[-1][:6]
    x = g.features(z)
    for i,name in enumerate(z[0]):
        others = np.delete(z[0],i,axis=0)
        got = []
        for j in range(1,50):
            u = others[:,j-1:j+2]
            s = np.sign(u[np.isfinite(u).all(axis=1)])
            if len(s)>=8:
                got.append((j,len(s),s.sum(axis=0)))
        j,n,s = max(got,key=lambda r:abs(r[2][1]))
        assert x[0,i,0]==len(got)
        assert tuple(x[0,i,[1,3,4]])==(j,n,s[1])
        if np.isfinite(name[j-1:j+2]).all():
            assert x[0,i,5]==pytest.approx(-2.*s[1]*s[2]/(s[1]**2+s[2]**2))
    np.testing.assert_array_equal(x,g.features(z*8.))
    np.testing.assert_array_equal(x,g.features(z[:,::-1])[:,::-1])
    assert sum(g.orientation(z).values())==x[:,:,2].sum()


def test_mirror():
    z = np.zeros((1,17,51))
    z[0,1:,30] = 1.
    z[0,1:11,31] = -1.
    z[0,0,30:32] = 1.,-.5
    x = g.features(z)
    y = g.features(z[:,:,::-1])
    assert x[0,0,1]==30 and x[0,0,11]==.8
    for j in [5,8,11]:
        assert x[0,0,j]==y[0,0,j+1]
    z[0,1:,10] = -1.
    assert g.features(z)[0,0,1]==10
    z[0,0,9] = np.nan
    a = g.features(z)
    assert a[0,0,1]==10 and a[0,0,2]==0 and not a[0,0,5:].any()
    z[:] = 0.
    assert (g.features(z)[:,:,1]==-1).all()
    z[:,9:,:] = np.nan
    z[:,:9,:] = 1.
    assert g.features(z)[0,0,2]==1
    z[:,8,:] = np.nan
    assert g.features(z)[0,0,2]==0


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
