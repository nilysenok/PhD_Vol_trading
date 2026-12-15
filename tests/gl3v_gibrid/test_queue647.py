import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue636 as g, queue647 as proj, screen647 as run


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
    u = np.random.default_rng(647).random(raw.shape)
    raw[u<.12] = 0.
    raw[u>.92] = np.nan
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


def test_events():
    raw = np.ones((2,17,51))
    raw[0,[1,2],1] = np.nan
    raw[1,1,1] = raw[1,2,3] = np.nan
    raw[:,3,2:4] = 0.
    raw[:,4,2] = 0.
    raw[:,5,2] = np.nan
    x = proj.events(raw)
    assert x[0,0,0]==2*x[1,0,0] and x[0,0,1]==x[1,0,1]
    assert x[0,0,3]==x[0,0,5]==1./400.
    assert x[0,1,1]==1./400. and x[0,3,3]==x[0,4,5]==0.
    raw[:,0] = np.nan
    np.testing.assert_array_equal(x[:,0],proj.events(raw)[:,0])
    assert not proj.events(np.full_like(raw,np.nan)).any()


def test_second():
    x = np.arange(-3,4,dtype=float)
    w = np.linspace(.1,1.,7)
    for r in (np.exp(-2.*x),np.exp(.1*x),np.exp(x)):
        assert proj.second(x,r,w,x*0.)[0]==proj.solve(x,r,w)[0]
        assert proj.second(x,r,w,x*0.+.5)[0]==0.
        b = .13*x
        gamma,kkt = proj.second(x,r,w,b)
        assert kkt<1.e-10
        def loss(g):
            off = b+g*(1.-2.*abs(b))*x
            return np.sum(w*(off*r-np.log1p(off)))+11.*g*g
        assert loss(gamma)<=min(loss(g) for g in np.linspace(-1./6,1./6,300))+1.e-11


def test_exposure():
    names,panel,d,raw = build()
    days = d[160:260]
    x,u,net = run.extract(d,raw,days,days[0])
    future = raw.copy()
    future[191:] = 0.
    early,_,past = proj.signals(d,future,days[:32],days[0])
    np.testing.assert_array_equal(x[:32],early)
    np.testing.assert_array_equal(net,past)
    assert u[9]==d[168]
    y,v = run.p.labels(panel,days,names,22)
    f = np.ones_like(y)
    sample = proj.sample(names,days,x,y,v,f)
    base = dict.fromkeys(proj.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        proj.apply([sample],days[-1],x,base)
    for z in proj.apply([],days[0],x,base)[0].values():
        np.testing.assert_array_equal(z,f)


def test_branch():
    names,panel,axis,raw = build()
    for i in range(0,16,2):
        raw[i:i+10,i:i+2,:4] = np.nan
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
    assert len(out['graph'])==1360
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
