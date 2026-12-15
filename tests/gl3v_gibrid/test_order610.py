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


from models_v2.gl3v.gibrid import order610 as g,screen610 as run


def test_full_branch_synthetic(monkeypatch):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen610
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen610,'source',lambda end:panel)
    grid = {d:np.linspace(19.,21.,51) for d in dates.to_numpy('datetime64[D]')}
    monkeypatch.setattr(o,'read',lambda end:grid)
    out = defaultdict(list)
    screen610.branch('fake',2015,BytesIO(),out,BytesIO())
    assert len(out['ledger'])==20*3
    assert len(out['features'])==6


def test_polarization():
    x,y = np.random.default_rng(42).normal(size=(2,6,22,17))
    assert abs(g.STEP.sum())<1.e-12 and abs(g.STEP@g.TIME)<1.e-12
    assert np.isclose(g.STEP@g.STEP,1.)
    def a(e):
        return g.energy(e)[1]
    direct = ((x-x.mean(axis=1,keepdims=True))*(y-y.mean(axis=1,keepdims=True))).sum(axis=1)/21.
    direct -= .5*((x[:,1::2]-x[:,::2])*(y[:,1::2]-y[:,::2])).mean(axis=1)
    np.testing.assert_allclose(a(x+y)-a(x)-a(y),2.*direct,atol=2.e-15)
    np.testing.assert_allclose(g.window(x)[:,:,4:],g.window(x+1.5)[:,:,4:],atol=1.e-13)


def test_matching():
    e = np.repeat(np.arange(11),2).reshape(1,-1,1)*np.ones((1,1,17))
    x = g.window(e)
    np.testing.assert_allclose(x[:,:,5],.5)
    assert not x[:,:,11].any()
    assert not g.window(np.ones_like(e))[:,:,4:].any()
    assert (x[:,:,6]<0).all()
    z = g.expand(g.window(e*np.random.default_rng(9).normal(size=e.shape)))
    for i,channel in enumerate(g.CHANNELS):
        v = g.columns(z[0],channel+'C')
        np.testing.assert_array_equal(v[:,4],np.roll(z[0,:,5+3*i],-1))


@pytest.mark.parametrize('h',[1,5,22])
def test_maturity(h):
    frame,names,d = fixture()
    xp = np.ones((len(d),17))
    tp = d[72]
    def make(x):
        return g.records(x,d,names,h,xp,0)
    full = make(frame)
    assert d[45] not in full[0] and g.BREAK not in full[0]
    x = g.features([full],full[0])[0]
    assert not x[:22].any() and x[22,:,0].all()
    flipped = frame.copy()
    flipped.loc[frame.date>=pd.Timestamp(tp),'rv'] = 1.e8
    for other in (frame.loc[frame.date<pd.Timestamp(tp)],flipped):
        for v,w in zip(g.features([full],d[:73]),g.features([make(other)],d[:73])):
            np.testing.assert_array_equal(v,w)
    zeros = frame.copy()
    zeros.loc[zeros.date.eq(pd.Timestamp(tp)),'rv'] = 0.
    assert tp not in make(zeros)[0]
    with pytest.raises(ValueError):
        g.features([full,full],d)


def test_stream():
    from hashlib import sha256
    v = bytes(17*13*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,13)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,13)
