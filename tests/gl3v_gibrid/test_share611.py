import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import pair591 as p, strip608 as f, option597 as o


def fixture():
    names = ['IRAO']+[f'T{i:02}' for i in range(16)]
    d = pd.date_range('2014-11-01',periods=115)
    rng = np.random.default_rng(591)
    x = pd.DataFrame(dict(ticker=np.repeat(names,len(d)),date=list(d)*17,
                          rv=np.exp(.1*rng.normal(size=17*len(d))),jump=0.))
    x.jump = .2*x.rv
    x = x.loc[~((x.ticker=='T01')&x.date.eq(d[45]))]
    return x,names,d.to_numpy('datetime64[D]')


from models_v2.gl3v.gibrid import share611 as g,screen611 as run


def test_full_branch_synthetic(monkeypatch):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen611
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen611,'source',lambda end:panel)
    grid = {d:np.linspace(19.,21.,51) for d in dates.to_numpy('datetime64[D]')}
    monkeypatch.setattr(o,'read',lambda end:grid)
    out = defaultdict(list)
    screen611.branch('fake',2015,BytesIO(),out,BytesIO())
    assert len(out['ledger'])==23*3
    assert len(out['features'])==6


def test_response():
    rng = np.random.default_rng(42)
    e = rng.normal(size=(5,22,17))
    q = g.profile(e)
    np.testing.assert_allclose(q.sum(axis=1),0.,atol=2.e-15)
    assert not g.profile(np.ones_like(e)).any()
    order = rng.permutation(17)
    np.testing.assert_allclose(g.profile(e[:,:,order]),q[:,order],atol=2.e-15)
    w = np.zeros((5,17,8))
    w[:,:,0] = 1.
    w[:,:,1:5] = q
    w[:,:,5:] = rng.normal(size=(5,1,3))
    z = g.expand(w)
    params = {r:(True,np.ones(g.columns(z[0],r).shape[1])) for r in g.RULES[2:]}
    v = np.ones((5,17))
    _,_,checks = g.issue(z,v,v,params,list(range(17)))
    for row in checks:
        assert (row['deviation']>1.e-10)==row['rule'].endswith('G')


def test_mixed():
    masks = np.tile((1<<17)-1-(1<<np.arange(17)),(5,1))
    dates = np.broadcast_to(np.array(['2015-03-09','2015-03-10','2015-03-11'],dtype='datetime64[D]'),(5,17,3)).copy()
    raw = np.ones((5,17,len(g.FIELDS)))
    masks[1,2] -= 1
    dates[2,1,-1] += 1
    dates[3] = np.datetime64('NaT')
    raw[4,2,0] = 0.
    np.testing.assert_array_equal(g.synchronized(raw,masks,dates)[0],[1,0,0,0,0])


def test_identity():
    mu = np.array([.9,1.1])
    u = g.center(np.log(mu))
    np.testing.assert_allclose((mu*(1.-np.exp(-u))-u).mean(),1.-np.sqrt(.99))
    np.testing.assert_allclose((mu*(np.exp(u)-1)-u).mean(),1.01/np.sqrt(.99)-1.)


@pytest.mark.parametrize('h',[1,5,22])
def test_maturity(h):
    frame,names,d = fixture()
    xp = np.ones((len(d),17))
    tp = d[72]
    def make(x):
        return g.records(x,d,names,h,xp,0)
    def keys(days):
        return np.ones(len(days),bool),np.ones((len(days),3))
    full = make(frame)
    assert d[45] not in full[0] and f.BREAK not in full[0]
    x = g.features([full],full[0],keys(full[0]))[0]
    assert not x[:22].any() and x[22,:,0].all()
    flipped = frame.copy()
    flipped.loc[frame.date>=pd.Timestamp(tp),'rv'] = 1.e8
    for other in (frame.loc[frame.date<pd.Timestamp(tp)],flipped):
        for v,w in zip(g.features([full],d[:73],keys(d[:73])),g.features([make(other)],d[:73],keys(d[:73]))):
            np.testing.assert_array_equal(v,w)
    zeros = frame.copy()
    zeros.loc[zeros.date.eq(pd.Timestamp(tp)),'rv'] = 0.
    assert tp not in make(zeros)[0]
    with pytest.raises(ValueError):
        g.features([full,full],d,keys(d))


def test_stream():
    from hashlib import sha256
    v = bytes(17*8*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,8)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,8)
