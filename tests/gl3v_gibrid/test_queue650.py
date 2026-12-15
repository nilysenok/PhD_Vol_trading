import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import tetrad648 as g, paths650 as paths, queue650 as proj, screen650 as run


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


def test_enumerate():
    from itertools import product
    a = np.random.default_rng(16).normal(size=(4,4))*.2
    for m,(v,own) in enumerate(paths.tableaux(a,5),1):
        direct = np.zeros_like(v[:4])
        for route in product(range(4),repeat=m+1):
            start,last = route[0],route[-1]
            price = np.prod([a[y,x] for x,y in zip(route,route[1:])])
            names = [j for j in range(4) if j!=last]
            changes = [y for x,y in zip(route,route[1:]) if x!=y]
            if not changes:
                continue
            if start==last:
                direct[2,last,names.index(changes[0])] += price
            else:
                k = 0 if len(changes)==1 else 3 if last in changes[:-1] else 1
                direct[k,last,names.index(start)] += price
        np.testing.assert_allclose(v[:4],direct,atol=1.e-13)
        if m<=2:
            np.testing.assert_array_equal(v[3],0.)
        else:
            assert np.max(abs(v[3]))>0.


def test_degenerate():
    a = np.diag([.8,-.4,0.,.1])
    v,mu = paths.routes(a,23)
    np.testing.assert_array_equal(v,0.)
    np.testing.assert_allclose(mu,np.mean([np.diag(a)**m for m in range(24)],axis=0))
    assert not paths.fit(np.zeros((250,4)))[-1]
    a,center,q,ix,ok = paths.fit(np.tile(np.arange(100.)[:,None],(1,4)))
    assert ok and q>=1.
    np.testing.assert_allclose(a[0],a[1],atol=1.e-13)


def test_symmetry():
    a = np.random.default_rng(650).normal(size=(4,4))*.2
    v,mu = paths.routes(a,6)
    ix = [2,3,1,0]
    perm,_ = paths.routes(a[ix][:,ix],6)
    np.testing.assert_allclose(perm[:4],v[:4,ix][:,:,ix],atol=1.e-14)
    x = np.arange(4.)[None,:]
    w = np.stack((v,v))
    f = paths.apply(a,w,x,np.ones_like(x))
    np.testing.assert_allclose(f[:,:,2,0],f[:,:,2,3])
    np.testing.assert_allclose(f[:,:,2,0],f[:,:,2,1])
    np.testing.assert_array_equal(paths.apply(a,w,x,np.zeros_like(x))[:,:,2,0],0.)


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
    x,u,net,meta = proj.extract(d,rv,names,days,days[0],22)
    future = rv.copy()
    future[191:] = 0.
    early,_,past,_ = proj.signals(d,future,names,days[:32],days[0],22)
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
