import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import tetrad648 as g, dual651 as paths, queue651 as proj, screen651 as run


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
    return names,panel,d,rv


def test_constraints():
    rng=np.random.default_rng(202)
    f=np.exp(rng.normal(size=(90,17)))
    x=rng.normal(size=f.shape)
    f[0]=1.
    f[1]=1.+1.e-14*f[1]
    x[2]=f[2]
    active=np.ones(len(x),bool)
    active[3]=False
    q=paths.coordinates(f,x,active)
    for t in (0.,.9,-1.,1.):
        b,_=paths.steps(q,(t,t,t))
        np.testing.assert_array_equal(b[:4],0.)
        np.testing.assert_allclose(b[:,:,[0,1,2,4,5]].mean(axis=1),0.,atol=1.e-12)
        for k in (0,1,3):
            np.testing.assert_allclose((f/(1.+b[:,:,k])).sum(axis=1),f.sum(axis=1),rtol=1.e-12)
        np.testing.assert_allclose(paths.rms(b[:,:,0]),paths.rms(b[:,:,4]),atol=1.e-13)
        if not t:
            np.testing.assert_array_equal(b,0.)
        other=paths.coordinates(f*100.,x,active)
        np.testing.assert_allclose(paths.steps(other,(t,t,t))[0],b,atol=1.e-12)
    with pytest.raises(ValueError):
        paths.coordinates(f*0.,x,active)


def test_solver():
    x=np.array([.08,-.09,.02])
    w=np.ones(3)
    for y,t in (([1000.,1.,1.],-1.),([1.,1000.,1.],1.),([1.]*3,0.)):
        assert paths.fit(x,np.array(y),w)==(t,0.)
    t,k=paths.fit(x,np.array([1.6,.8,1.]),w)
    assert -1.<t<0. and k<1.e-13


def test_histories():
    names,panel,d,rv = build()
    z = g.histories(d,rv,names)
    assert np.isnan(z[:22]).all()
    assert z[172,4]==-1.
    assert g.mature(rv,z,5)[2]>0
    q = np.flatnonzero(d==np.datetime64('2015-01-20')).item()
    assert np.isnan(z[q,0])
    rv[q,0] = 1.e9
    np.testing.assert_array_equal(z,g.histories(d,rv,names))


def test_exposure():
    names,panel,d,rv = build()
    days = d[160:260]
    xp=np.exp(np.random.default_rng(410).normal(size=(100,17)))
    x,u,net,meta = proj.extract(d,rv,names,days,days[0],22,xp)
    future = rv.copy()
    future[191:] = 0.
    early,_,past,_ = proj.extract(d,future,names,days[:32],days[0],22,xp[:32])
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
    assert len(out['graph'])==8670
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
