import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue636 as g, queue643 as proj, screen643 as run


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


def test_mixed_moments():
    from itertools import permutations
    rng = np.random.default_rng(99)
    x,y = rng.normal(size=(2,1,8))
    groups = list(permutations(range(8),4))
    for j in range(3):
        v = proj.moment(x,y,np.array([8]),j)[0]
        u,b = x[0],y[0]
        direct = np.mean([(u[a]*u[c]*u[d]*u[e],u[a]*u[c]*u[d]*b[e],
                           -u[a]*b[c]*b[d]*b[e])[j] for a,c,d,e in groups])
        assert v==pytest.approx(direct,abs=1.e-13)


def test_paired():
    raw = np.full((4,17,51),np.nan)
    raw[:,1:10,0] = 2.
    raw[:3,1:10,1] = 0.
    raw[1,1:10,1] = 1.
    raw[2,1:10,1] = -1.
    raw[3,9:,1] = 1.
    x = proj.paired(raw)
    assert x[0,0,0]==pytest.approx(1.)
    assert x[1,0,4]==pytest.approx(8./25.)
    assert x[2,0,8]==pytest.approx(2./25.)
    assert not x[3].any()
    assert not proj.paired(raw[:,:,::-1])[0].any()
    np.testing.assert_allclose(x,proj.paired(raw*3.),atol=1.e-14)
    ids = np.random.default_rng(341).permutation(17)
    m = np.arange(12)%4!=1
    np.testing.assert_allclose(x[:,ids][:,:,m],proj.paired(raw[:,ids])[:,:,m],atol=1.e-14)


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
    sample = proj.sample(names,days,x,y,v,classes,f)
    base = dict.fromkeys(proj.PARENTS,f)
    with pytest.raises(ValueError,match='maturity'):
        proj.apply(train,[sample],days[0],x,base,22)
    null,_,_,_ = proj.apply(train,[],days[0],x,base,22)
    for z in null.values():
        np.testing.assert_array_equal(z,f)


def test_constants():
    d = np.arange(25).astype('datetime64[D]')
    y = np.ones((25,17))
    x = np.ones((25,17,26))
    x[:23,0,14] = np.arange(23)
    names = list(range(17))
    z = proj.sample(names,d,x,y,np.tile(d[:,None]+1,(1,17)),
                    np.ones((25,17,6),int),y)
    info = proj.prepare(z,0,'R')
    assert info[3].sum()==1 and info[5]==25
    scale,t,l,err = proj.slopes(z,np.ones((17,3)),info,'R')
    assert scale>0 and t==0. and not l.any()


def test_size_identity():
    y = np.ones((1,17))
    y[0,:3] = [1.,2.,3.]
    j = np.zeros((1,17,1),int)
    j[0,:3,0] = [1,0,2]
    b = np.zeros_like(y)
    b[0,:3] = .25
    pred = dict(XP=np.ones_like(y),FC=np.ones_like(y),FR=np.ones_like(y)/(1.+b))
    row = proj.diagnostic(j,y,pred,'FR',(0,b,np.ones(17)))
    assert row['size']==pytest.approx(row['hit'])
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
