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


from models_v2.gl3v.gibrid import position612 as g,screen612 as run


def test_full_branch_synthetic(monkeypatch):
    from io import BytesIO
    from collections import defaultdict
    from models_v2.gl3v.gibrid import screen612
    dates = pd.bdate_range('2014-06-02','2015-12-31')
    names = [f'T{j:02}' for j in range(17)]
    rng = np.random.default_rng(607)
    values = np.exp(rng.normal(size=len(dates)*17))
    panel = pd.DataFrame(dict(ticker=np.repeat(names,len(dates)),date=list(dates)*17,
                              rv=values,jump=.2*values))
    monkeypatch.setattr(screen612,'source',lambda end:panel)
    out = defaultdict(list)
    screen612.branch('full',2015,BytesIO(),out,BytesIO())
    assert len(out['ledger'])==20*3
    assert len(out['features'])==6
    frame = {k:pd.DataFrame(v) for k,v in out.items()}
    for key in ('ledger','groups'):
        frame[key]['block'] = frame[key]['block'].replace({'2015':'2016'})
    assert len(run.decision(frame))==9



def test_physical():
    panel,names,d = fixture()
    v,y = g.history(panel,names)
    assert d[45] not in v and g.BREAK not in v
    x,b = g.window((v,y),v)
    assert not x[:44].any() and x[44,:,0].all()
    np.testing.assert_array_equal(b[44],v[[0,22,43]])
    bad = panel.copy()
    bad.loc[panel.date>=pd.Timestamp(v[53]),'rv'] = 1.e10
    for other in (bad,panel.loc[panel.date<pd.Timestamp(v[53])]):
        a,t = g.window(g.history(other,names),v[:54])
        np.testing.assert_array_equal(a,x[:54])
        np.testing.assert_array_equal(t,b[:54])


def test_measures():
    a = np.ones((44,17))
    assert np.all(g.measures(a)[:,:,1]==.5)
    a[:,0] = 100.
    x = g.measures(a)
    assert np.all(x[:,0,1]==1) and np.all(x[:,0,2]==0)
    assert np.all(x[:,1,1]==7.5/16)
    a[:,0] *= 5.
    y = g.measures(a)
    assert np.all(x[:,0,2]==y[:,0,2]) and np.all(y[:,1,2]>x[:,1,2])
    np.testing.assert_allclose(y,g.measures(a*np.arange(1,45)[:,None]),atol=1.e-14)


def test_tie():
    x = np.zeros((1,44,17,3))
    x[:,22,0,0],x[:,43,0,0] = -1.,1.
    x[:,22:,0,1] = 1.
    q,d,k,control = g.statistics(x)
    assert k[1][0,0]==-1. and k[0][0,0]==1.
    np.testing.assert_allclose(21.*(q-x[:,23:,:,0].mean(axis=1)),k[1])


def test_order():
    panel,names,d = fixture()
    v,y = g.history(panel,names)
    z,_ = g.window((v,y),v[44:45])
    perm = np.random.default_rng(42).permutation(17)
    m,_ = g.window((v,y[:,perm]),v[44:45])
    obs = g.measures(y[:44])
    fake = g.statistics(np.r_[obs[::2],obs[1::2]][None,:,:,:])[2]
    for j in range(3):
        np.testing.assert_allclose(z[:,:,6+3*j],g.center(g.c(fake[j])))
    np.testing.assert_allclose(m,z[:,perm],atol=1.e-13)
    for rule in g.RULES[2:]:
        if not rule.endswith('G'):
            np.testing.assert_allclose(g.columns(g.expand(z)[0],rule).sum(axis=0),0.,atol=3.e-15)


def test_limits():
    rows = [dict(branch=b,h=h,available=1) for b,n in [('full',3),('T2019',9)]
            for h in (1,5,22) for _ in range(n)]
    run.sufficient(rows)
    with pytest.raises(ValueError):
        run.sufficient(rows[1:])
    with pytest.raises(ValueError):
        run.sufficient(rows[:-1])


def test_stream():
    from hashlib import sha256
    v = bytes(17*13*8)
    f = pd.DataFrame([dict(days=1,sha256=sha256(v).hexdigest())])
    run.validate(v,f,13)
    for data in [v[:-1],v+b'A',v[:-1]+b'A']:
        with pytest.raises(ValueError):
            run.validate(data,f,13)
