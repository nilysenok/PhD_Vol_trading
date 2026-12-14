"""Only synthetic inputs."""
import pandas as pd
import numpy as np
import pytest
from personal_r5 import predict,evaluate,assignments,KEYS,FORECASTS,LEVELS,SHIFTS,MODELS
from report_r5 import summarize
from test_r3 import sample
from cross_r3 import join

NAMES = [f'S{i:02}' for i in range(17)]
TAU = pd.Timestamp('2018-04-01')


def panel():
    p = sample()
    p['ticker'] = p.ticker.map(dict(enumerate(NAMES)))
    return p


def inputs():
    p = panel()
    return p[p.tp<TAU].copy(),p.loc[p.date.dt.quarter.eq(2),KEYS+FORECASTS]


def test_assignment():
    peers = assignments(NAMES[::-1])
    for name in NAMES:
        assert sorted(peers[name])==[i for i in NAMES if i!=name]
    for k in range(16):
        assert sorted(peers[name][k] for name in NAMES)==NAMES
    with pytest.raises(ValueError):
        assignments(NAMES[1:])


def test_constant():
    p = panel()
    p[FORECASTS+['rv']] = 1.
    b = evaluate(p,NAMES)
    assert not b.Z.any()
    assert b[MODELS].eq(1.).all(axis=None)
    summary = summarize(b)
    assert len(summary['registry'])==44 and len(summary['tests'])==12
    assert len(summary['names'])==68 and not summary['tests'].passed.any()


def test_cold_and_missing():
    t,q = inputs()
    b = predict(t.iloc[:0],q,TAU,NAMES)
    assert b.t.eq(0.).all() and b.a.eq(0.).all()
    assert b.M.eq(b.F).all() and b.C.eq(b.F).all()
    s = t[t.ticker==NAMES[0]].iloc[:1].assign(F=1.,G=1.,g1=2.,g5=.5,f1=1.,f5=1.,rv=19.)
    a = predict(s,q[q.ticker!=NAMES[0]].assign(F=1.,G=.5),TAU,NAMES)
    assert a.M.eq(a.F).all() and a.C.eq(2.).all() and a.Ni.eq(0).all()
    np.testing.assert_allclose(a.t,np.log(2.))


def test_exact_repeated_amplitude():
    t,q = inputs()
    t = t.assign(F=1.,G=1.,g1=2.,g5=.5,f1=1.,f5=1.,rv=.2)
    a = predict(t,q,TAU,NAMES)
    for m in 'MC':
        for k in SHIFTS:
            np.testing.assert_allclose(a[f'{k}_{m}'],a[f'T_{m}'],atol=0.,rtol=1.e-14)


def test_current_change():
    t,q = inputs()
    a = predict(t,q,TAU,NAMES)
    b = predict(t,q.assign(g1=1e2,g5=.01,f1=10.,f5=.1),TAU,NAMES)
    for m in 'MC':
        for k in ['B','T','A']+SHIFTS:
            assert a[f'{k}_{m}'].eq(b[f'{k}_{m}']).all()


@pytest.mark.parametrize('which',['f1','g1','f5','g5'])
def test_equal_link(which):
    t,q = inputs()
    q = q.assign(F=1.,G=1.,f1=.1,g1=.1,f5=.5,g5=.5)
    assert predict(t,q,TAU,NAMES).Z.all()
    q[which] = .5 if which.endswith('1') else 1.
    a = predict(t,q,TAU,NAMES)
    assert not a.Z.any() and a.ZG_C.eq(a.B_C).all() and a.ZG_M.eq(a.B_M).all()


def test_scale():
    p = panel()
    a = evaluate(p,NAMES)
    p[FORECASTS+['rv']] *= 2**15
    b = evaluate(p.sample(frac=1.,random_state=5),NAMES[::-1])
    b[FORECASTS+LEVELS+['rv']] /= 2**15
    pd.testing.assert_frame_equal(a.set_index(KEYS).sort_index(),b.set_index(KEYS).sort_index(),check_exact=True)
    s = summarize(a)
    assert s['summary'].shape==(4,72)


def test_separated_dates():
    p = panel()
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
    p = panel()
    t,q = inputs()
    p.loc[0,'tp'] = TAU
    a = predict(p,q,TAU,NAMES)
    p.loc[p.tp>=TAU,['rv']+FORECASTS] = np.nan
    pd.testing.assert_frame_equal(a,predict(p,q,TAU,NAMES),check_exact=True)
    for day,request in q.groupby('date'):
        b = predict(p[p.tp<TAU],request,TAU,NAMES)
        pd.testing.assert_frame_equal(b,a[a.date==day].reset_index(drop=True),check_exact=True)


def test_invalid():
    t,q = inputs()
    for v in [np.nan,0.,np.inf]:
        with pytest.raises(ValueError):
            predict(t,q.assign(f1=v),TAU,NAMES)
    with pytest.raises(ValueError):
        predict(t,q.assign(rv=1.),TAU,NAMES)
    with pytest.raises(ValueError):
        predict(t,pd.concat([q,q]),TAU,NAMES)
