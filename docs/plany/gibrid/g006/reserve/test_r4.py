"""R4 synthetic checks only."""
import numpy as np
import pandas as pd
import pytest
from bounds_r4 import evaluate,predict,KEYS,FORECASTS,LEVELS,EXACT,LOGS,REPEATS,NEW
from report_r4 import summarize
from test_r3 import sample
from cross_r3 import join

TAU = pd.Timestamp('2018-04-01')


def inputs():
    p = sample()
    t = p[p.tp<TAU].copy()
    q = p.loc[p.date.dt.quarter.eq(2),KEYS+FORECASTS]
    return t,q


def test_constant():
    p = sample()
    p[FORECASTS+['rv']] = 1.
    b = evaluate(p)
    assert b.inside.all() and b.a0.eq(.5).all() and b.a1.eq(.5).all()
    assert b[NEW+REPEATS].eq(1.).all(axis=None)
    summary = summarize(b)
    assert len(summary['registry'])==9 and len(summary['tests'])==14
    assert (summary['summary'][NEW]==0).all(axis=None)
    assert not summary['tests'].passed.any()


def test_cold_and_missing():
    t,q = inputs()
    b = predict(t.iloc[:0],q,TAU)
    assert b.a0.eq(.5).all() and b.v0.eq(0.).all()
    assert b.M0.eq(b.F).all()
    s = t[t.ticker==0].assign(F=1.,G=1.,g1=2.,g5=.5,f1=1.,f5=1.)
    a = predict(s,q.assign(ticker=q.ticker+20,F=1.,G=.5),TAU)
    assert a.M0.eq(a.F).all()
    np.testing.assert_allclose(a.dbar,np.log(2.))
    np.testing.assert_allclose(a.ubar,np.log(2.))


def test_exact_boundary():
    t,q = inputs()
    t = t.iloc[:1].assign(G=1.,rv=np.nextafter(1.,2.))
    b = predict(t,q.iloc[:1].assign(G=1.),TAU)
    assert b.above.item() and b.M0.item()==b.U0.item()==1.


def test_r3_identity():
    t,q = inputs()
    b = predict(t,q,TAU)
    r = predict(t,q.assign(g1=1e2,g5=.01,f1=10.,f5=.1),TAU)
    pd.testing.assert_frame_equal(b[['M0','B','T']],r[['M0','B','T']],check_exact=True)
    no = predict(t,q.assign(f1=1.,f5=1.,g1=1.,g5=1.),TAU)
    assert no.S.eq(no['T']).all() and no.v1.eq(0.).all()
    for col in ['W','E','D','U','R']:
        assert no[col].eq(no.B).all()


@pytest.mark.parametrize('level',[3.,.05])
def test_mirror(level):
    t,q = inputs()
    t = t.assign(F=1.,G=1.,rv=level)
    q = q.assign(F=1.,G=1.,f5=1.,g5=1.,f1=.9,g1=1.2)
    a = predict(t,q,TAU)
    b = predict(t,q.assign(f1=1/1.2,g1=1/.9),TAU)
    np.testing.assert_allclose(a.R,b.E,atol=0.,rtol=1e-14)
    assert (a.E.eq(a.D) if level<1 else a.E.eq(a.U)).all()
    assert (a.D.eq(a.B) if level>1 else a.U.eq(a.B)).all()


def test_scale():
    p = sample()
    a = evaluate(p)
    p[FORECASTS+['rv']] *= 2**15
    b = evaluate(p.sample(frac=1.,random_state=5))
    b[FORECASTS+LEVELS+['rv']] /= 2**15
    pd.testing.assert_frame_equal(a.set_index(KEYS).sort_index(),b.set_index(KEYS).sort_index(),check_exact=True)
    assert summarize(a)['summary'].shape==(4,29)


def test_separated_dates():
    p = sample()
    raw = {h:p.assign(tp=p.date+pd.Timedelta(days=h)) for h in (1,5,22)}
    a = join(raw)
    for h in [1,5]:
        raw[h]['rv'] = 0.
    pd.testing.assert_frame_equal(a,join(raw))
    with pytest.raises(ValueError):
        join({**raw,1:raw[1].iloc[1:]})
    with pytest.raises(ValueError):
        join({**raw,5:raw[1]})
    with pytest.raises(ValueError):
        join({**raw,5:pd.concat([raw[5],raw[5]])})


def test_future():
    p = sample()
    t,q = inputs()
    p.loc[0,'tp'] = TAU
    a = predict(p,q,TAU)
    p.loc[p.tp>=TAU,['rv']+FORECASTS] = np.nan
    pd.testing.assert_frame_equal(a,predict(p,q,TAU),check_exact=True)
    for day,request in q.groupby('date'):
        b = predict(p[p.tp<TAU],request,TAU)
        pd.testing.assert_frame_equal(b,a[a.date==day].reset_index(drop=True),check_exact=True)


def test_invalid():
    t,q = inputs()
    for v in [np.nan,0.,np.inf]:
        with pytest.raises(ValueError):
            predict(t,q.assign(f1=v),TAU)
    with pytest.raises(ValueError):
        predict(t,q.assign(rv=1.),TAU)
    with pytest.raises(ValueError):
        predict(t,pd.concat([q,q]),TAU)


def test_close():
    t,q = inputs()
    a = predict(t,q.assign(G=1.,g1=np.nextafter(1.,2.),g5=1.,f1=1.,f5=1.),TAU)
    assert a.up.all() and not a.down.any() and a.a1.eq(0.).all()
    np.testing.assert_allclose(a.v1,np.log1p(2.**-52),atol=0.,rtol=1e-14)
