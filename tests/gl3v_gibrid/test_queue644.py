import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue636 as g, queue644 as proj, screen644 as run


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


def test_paired():
    raw = np.full((5,17,51),np.nan)
    raw[:,1:10,0] = 2.
    raw[:4,1:10,1] = 0.
    raw[1,1:10,1] = 1.
    raw[2,1:10,1] = -1.
    raw[4,9:,1] = 1.
    raw[:,0,0] = 0.
    raw[:,0,1] = -1.
    raw[3,0,0] = np.nan
    x = proj.paired(raw)
    assert x[0,0,0]==1 and x[0,0,1]==1 and x[0,0,5]==-1
    assert x[1,0,6]==1 and x[1,0,7]==0.
    assert x[2,0,12]==1 and x[2,0,13]==pytest.approx(1.-2./24.)
    assert not x[3:,0].any()
    np.testing.assert_allclose(x,proj.paired(raw*3.),atol=1.e-14)
    ids = np.random.default_rng(341).permutation(17)
    np.testing.assert_allclose(x[:,ids],proj.paired(raw[:,ids]),atol=1.e-14)


def test_lag():
    raw = np.ones((3,17,51))
    x,ready,t = proj.responses(raw)
    assert not t[0].any()
    np.testing.assert_allclose(t[1],x[0]/23.)
    np.testing.assert_allclose(t[2],2*x[0]/24.)
    raw[1,0,0] = 0.
    raw[1,0,1] = 0.
    raw[1,0,2] = np.nan
    z,q,a = proj.responses(raw)
    np.testing.assert_array_equal(t[:2],a[:2])
    assert q[1,0,0] and not q[1,0,1]
    np.testing.assert_allclose(a[2,0,0],x[0,0,0]/24.)
    np.testing.assert_allclose(a[2,0,1],x[0,0,1]/23.)


def test_exposure():
    names,panel,d,raw = build()
    present = run.axes(panel,names,d)
    clock = proj.parent.clocks(d,raw,present)
    days = d[160:260]
    values = proj.paired(raw)
    x,u,train = run.extract(clock,d,present,raw,days,values)
    future = raw.copy()
    future[191:] = 0.
    b = proj.parent.clocks(d,future,present)
    early,_ = proj.signals(b,d,days[:32],proj.paired(future))
    np.testing.assert_array_equal(x[:32],early)
    assert u[9,2]==d[167]
    y,v = run.p.labels(panel,days,names,22)
    classes = proj.outcomes(clock,days,v,22)
    f = np.ones_like(y)
    sample = proj.sample(names,days,x,y,v,classes,f,dict.fromkeys(proj.RULES,f))
    base = dict.fromkeys(proj.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        proj.apply(train,[sample],days[0],x,base,22)
    null,_,_,_ = proj.apply(train,[],days[0],x,base,22)
    for z in null.values():
        np.testing.assert_array_equal(z,f)


def test_constants():
    d = np.arange(25).astype('datetime64[D]')
    y = np.ones((25,17))
    x = np.ones((25,17,32))
    x[:23,0,15] = np.arange(23)
    names = list(range(17))
    z = proj.sample(names,d,x,y,np.tile(d[:,None]+1,(1,17)),
                    np.ones((25,17,6),int),y,dict.fromkeys(proj.RULES,y))
    info = proj.prepare(z,0,'R')
    assert info[3].sum()==1 and info[5]==25
    scale,t,err = proj.slopes(z,info,0,'R')
    assert scale>0 and t==0. and err==0.
    y[0,0] = 10.
    assert proj.slopes(z,info,0,'R')==(scale,t,err)


def test_size_identity():
    y = np.ones((1,17))
    y[0,:3] = [1.,2.,3.]
    j = np.zeros((1,17,1),int)
    j[0,:3,0] = [1,0,2]
    b = np.zeros_like(y)
    b[0,:3] = .25
    pred = dict(XP=np.ones_like(y),FC=np.ones_like(y),FR=np.ones_like(y)/(1.+b))
    row = proj.diagnostic(j,y,pred,'FR',(0,b))
    assert row['linear']-row['cost']==pytest.approx(row['hit']+row['rest'])
    assert row['rest']==pytest.approx((2*np.log1p(.25)-1.25)/17.)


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
    assert len(out['ledger'])==345
    data = {k:pd.DataFrame(v) for k,v in out.items()}
    assert len(run.decision(data))==9
    ledger = data['ledger'].pivot(index=['block','h'],columns='rule',values='sha256')
    for k in proj.CHANNELS:
        assert (ledger[k+'R']!=ledger[k+'C']).any()
    assert len(out['effects'])==270
    rows = run.timed_support('full',2016,panel,axis,raw)
    assert len(rows)==36 and sum(r['active_size'] for r in rows)==27
    empty = run.timed_support('full',2016,panel,axis,np.full_like(raw,np.nan))
    assert not any(r['active_size'] for r in empty)


def test_stream():
    from hashlib import sha256
    v = bytes(17*3*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,3)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,3)
