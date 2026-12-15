import io
from collections import defaultdict
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import tetrad648 as g, queue648 as proj, screen648 as run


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


def test_tetrad():
    a = np.arange(1.,18.)
    m = (a[:,None]*a[None,::-1])[:,:,None]
    m[np.arange(17),np.arange(17)] = -100.
    np.testing.assert_array_equal(g.coefficients(m)[0],0.)
    m[7,1] += 9.
    r,d,h = g.coefficients(m)
    scale = np.mean(m[g.I,g.J]**2)
    q = np.where((g.I==7)&(g.J==1))[0].item()
    assert r[7,1,0]==pytest.approx(9.*h[q]/(scale+h[q]))
    temporal = np.concatenate((m,m*a[None,:,None]),axis=2)
    np.testing.assert_allclose(g.coefficients(temporal)[0],0.,atol=1.e-14)


@pytest.mark.parametrize('dim',[1,2])
def test_control(dim):
    rng = np.random.default_rng(dim)
    m = rng.normal(size=(17,17,dim))
    m[np.arange(17),np.arange(17)] = 0.
    r,d,_ = g.coefficients(m)
    parts,active,nuisance = g.project(m,d,r)
    assert active.all()
    actual,placebo,proj0 = parts.transpose(1,0,2)
    np.testing.assert_allclose(np.sum(actual**2,axis=1),np.sum(placebo**2,axis=1))
    np.testing.assert_allclose(np.einsum('ti,tij->tj',actual-placebo,nuisance),0.,atol=1.e-12)
    z = rng.normal(size=(4,17,dim))
    x,_ = g.act(m,z)
    ordinary = np.einsum('ijl,tjl->ti',r,z)/16
    np.testing.assert_allclose(x[:,:,0],ordinary,atol=1.e-12)
    np.testing.assert_allclose(g.act(m[:,:,::-1],z[:,:,::-1])[0][:,:,:4],x[:,:,:4],atol=1.e-12)
    z[:,1] = 100.
    np.testing.assert_allclose(g.act(m,z)[0][:,1,:4],x[:,1,:4])
    np.testing.assert_allclose(g.act(m,z)[0][:,1,5],x[:,1,5],atol=1.e-13)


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
    assert u[9,0]==d[168] and u[9,1]==d[167]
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
    assert len(out['graph'])==12240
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
