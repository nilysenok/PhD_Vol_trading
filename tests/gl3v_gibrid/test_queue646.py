import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import queue636 as g, queue646 as proj, screen646 as run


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


def test_project():
    i = np.arange(12)
    z = i[:,None]-i
    np.testing.assert_allclose(proj.parts(z),0.,atol=1.e-13)
    m = np.random.default_rng(1).normal(size=(12,12))
    np.fill_diagonal(m,0.)
    e,f = proj.parts(m)
    j,k = np.where(~np.eye(12,dtype=bool))
    x = np.concatenate((np.eye(12)[j],np.eye(12)[k]),axis=1)
    fit = np.linalg.lstsq(x,m[j,k],rcond=None)[0]
    np.testing.assert_allclose((e+f)[j,k],m[j,k]-np.einsum('ij,j->i',x,fit),atol=1.e-13)
    np.testing.assert_allclose(proj.parts(e+f),(e,f),atol=1.e-13)
    np.testing.assert_allclose(proj.parts(m+m.T)[1],0.)
    b = np.zeros_like(m)
    b[[1,2,3],[2,3,1]] = 1.
    e,f = proj.parts(b-b.T)
    np.testing.assert_array_equal(e,0.)
    np.testing.assert_array_equal(f,b-b.T)
    assert f[1,2]==1. and f[1,1]==0. and f[2,1]==-1.
    a = np.arange(12.)
    assert proj.cosine(a,-a)==pytest.approx(1.)
    assert proj.cosine(a,a*0)==1.


def test_pair_masks():
    x = np.full((2,17,51),np.nan)
    x[0,2:10,:2] = 1.
    x[1,3:11,:2] = 1.
    x[1,7,0] = 0.
    masks = proj.masks(x)
    assert masks[0,0,0]==sum(1<<j for j in range(2,10))
    assert masks[1,0,0]==sum(1<<j for j in range(3,11))
    assert masks[0,2,0]==0
    assert masks[0,0,1]==0
    net = proj.graph(x)
    assert net[0,7,8]==pytest.approx(1./27.)
    assert net[3,7,8]==pytest.approx(1./27.)
    assert net[3,2,10]==0.
    assert net[0,8,7]==pytest.approx(2./27.)
    x[0,7,0] = -1.
    assert proj.graph(x)[2,7,8]>0. and proj.graph(x)[2,8,7]==0.


def test_direct():
    _,_,_,raw = build()
    net = proj.graph(raw[:90])
    x = raw[100:101].copy()
    x[:,:,2:] = np.nan
    x[:,6:10] = np.nan
    ids = np.array([i for i in range(1,17) if i not in range(6,10)])
    w,norm = proj.family(net[:,ids][:,:,ids])
    z = proj.evaluate(net,x)
    for j in range(3):
        for k in range(6):
            def effect(u,v):
                return [u*v,abs(u*v),max(-u,0.)*max(v,0.)][j]
            t = int(j==2 and k==5)
            value = sum(w[j,k,i,l]*effect(x[0,a,t],x[0,b,1-t])
                        for i,a in enumerate(ids) for l,b in enumerate(ids))
            den = .5*norm[j,k]*(x[0,ids,:2]**2).sum()
            assert z[0,0,26+12*j+k]==pytest.approx(value/den if den else 0.,abs=1.e-12)
    x[:,0,:] = 100.
    np.testing.assert_allclose(z[0,0],proj.evaluate(net,x)[0,0])
    x[:] = 0.
    assert not proj.evaluate(net,x)[:,:,26:].any()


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


def test_additive_coverage():
    names,panel,axis,raw = build()
    net = proj.graph(raw)
    valid = np.isfinite(raw[:,:,:50:2])&np.isfinite(raw[:,:,1:50:2])
    n = np.einsum('tik,tjk->ij',valid.astype(float),valid.astype(float))
    np.fill_diagonal(n,0.)
    np.testing.assert_allclose(proj.parts(n),0.,atol=1.e-10)
    np.testing.assert_array_equal(net[3],n/(n+25.))
    assert np.max(abs(proj.parts(net[3])[0]))>1.e-12
    complete = np.ones_like(raw[:3])
    flat = proj.graph(complete)
    np.testing.assert_allclose(proj.parts(flat[3]),0.,atol=1.e-12)
    assert not proj.evaluate(flat,complete)[:,:,32+4].any()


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
