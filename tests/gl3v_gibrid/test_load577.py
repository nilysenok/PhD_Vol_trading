import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid import load577 as m


def frame(n=48):
    dates = pd.date_range('2015-01-01',periods=n)
    tp = np.repeat(dates,17)
    rng = np.random.default_rng(577)
    y = rng.lognormal(size=len(tp))
    return pd.DataFrame(dict(ticker=np.tile([f'a{k:02}' for k in range(17)],n),
        y=y,jump=y*rng.integers(0,2,size=len(tp)),B=1.,
        origin=tp-pd.Timedelta(days=2),date=tp-pd.Timedelta(days=1),tp=tp,
        sync_ready=1.,tri_joint=np.repeat(np.arange(n)%2,17),
        equity=np.repeat(rng.random(n),17),debt_fx=np.repeat(rng.random(n),17),coverage=.9))


def test_balanced_boundary():
    for days in (46,47,48):
        table = m.coefficients(frame(days),True)[5,'P']
        assert np.all(table[:,1]==days//2)
        assert np.all(table[:,2]==days-days//2-2)
        if days==46:
            np.testing.assert_array_equal(table[:,14:16],1.)
        else:
            assert np.any(table[:,16]!=0)


def test_skip_date():
    g = frame()
    g.loc[0,'origin'] -= pd.Timedelta(days=1)
    g.loc[17,'date'] -= pd.Timedelta(hours=6)
    assert m.rectangle(g.iloc[:-1])[0]==45
    g.loc[36,'equity'] = .333
    with pytest.raises(ValueError):
        m.rectangle(g)


def test_common_shock():
    z,b,channels = m.effects(np.arange(17.),np.ones(17),31,42)
    assert b==0.
    assert not channels['P'].any() and not channels['T'].any()
    assert abs(z.mean())<1.e-14
    assert not m.normalized(np.ones(17)).any()


def test_formula():
    rng = np.random.default_rng(5)
    y = rng.random((65,17))
    x = np.arange(65)%2==1
    e = rng.normal(size=17)
    z,b,_ = m.effects(e,y[x].mean(0)-y[~x].mean(0),sum(~x),sum(x))
    design = (x-x.mean())[:,None]*z
    np.testing.assert_allclose(design.sum(0),0.,atol=1.e-12)
    np.testing.assert_allclose(design.sum(1),0.,atol=1.e-12)
    assert b==pytest.approx((design*y).sum()/((design**2).sum()+17*22))


def test_limits():
    lam,a,b = m.limited(np.arange(-8.,9.),.25)
    assert 0<lam<1
    assert a.mean()==pytest.approx(1.) and b.mean()==pytest.approx(1.)
    assert min(a.min(),b.min())>=.5
    np.testing.assert_allclose(.75*a+.25*b,1.)


def test_censor_and_permutation():
    g = frame()
    before = m.coefficients(g,True)
    h = g.sample(frac=1.,random_state=8)
    for key,v in m.coefficients(h,True).items():
        np.testing.assert_array_equal(v,before[key])
    g.loc[g.index>=24*17,'y'] *= 10.
    for key,v in m.coefficients(g,True).items():
        np.testing.assert_array_equal(v[:,6:9],before[key][:,6:9])
    g['tri_joint'] = 1.
    for v in m.coefficients(g,True).values():
        np.testing.assert_array_equal(v[:,14:16],1.)


def test_roles():
    g = frame()
    y = g.y.to_numpy().reshape(-1,17)
    j = g.jump.to_numpy().reshape(-1,17)
    u = g[m.FUND].to_numpy()[::17]
    a = m.exposure(y,j,u)
    b = m.exposure(y[:,::-1],j[:,::-1],u)
    for k in a:
        np.testing.assert_allclose(a[k],b[k][::-1],atol=1.e-13)


def test_queries():
    g = frame()
    g['drop_train'] = False
    g['h'] = 1
    future = frame(80)
    future['drop_train'] = False
    future['h'] = 1
    full = pd.concat([g,future.iloc[len(g):]])
    def cut(b):
        training = m.runner.mem.mature((None,b),pd.Timestamp('2015-02-18'))
        return m.coefficients(training,True)
    original = cut(g)
    for v in (full,full.assign(y=full.y.where(full.tp<=g.tp.max(),1.e12))):
        for key,table in cut(v).items():
            np.testing.assert_array_equal(table,original[key])
