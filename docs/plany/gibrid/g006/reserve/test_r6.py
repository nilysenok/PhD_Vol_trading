"""Synthetic temporal and two-way model tests, no historical input."""
import pandas as pd
import numpy as np
import pytest
from decimal import Decimal as D, localcontext
from run_r6 import evaluate
from factors_r6 import predict,QUERY,PREC,KEYS,NAMES,RAW,TOL,ipf
from report_r6 import summarize,sign
from test_r5 import panel,NAMES as ROSTER
from cross_r3 import FORECASTS,join

TAU = pd.Timestamp('2018-04-01')


def inputs():
    p = panel()
    return p[p.tp<TAU].copy(),p.loc[p.date.dt.quarter.eq(2),QUERY]


@pytest.mark.parametrize('kind',['unit','separable','interaction','imbalanced'])
def test_sums(kind):
    with localcontext() as ctx:
        ctx.prec = PREC
        w = [[17+i+j for j in range(3)] for i in range(17)]
        target = [[D(1) for j in range(3)] for i in range(17)]
        if kind in ('separable','imbalanced'):
            target = [[D(i+1)*D(j+2)/12 for j in range(3)] for i in range(17)]
        if kind=='imbalanced':
            w[0] = [1000,2000,3000]
        if kind=='interaction':
            w = [[17]*3 for i in range(17)]
            target[0][:2],target[1][:2] = [D('.5'),D('1.5')],[D('1.5'),D('.5')]
        b,cycles,er,ec = ipf(w,target)
        assert er<=TOL and ec<=TOL and cycles<=10000
        expected = [[D(1)]*3 for i in range(17)] if kind=='interaction' else target
        for i in range(17):
            for j in range(3):
                assert abs(b[i][j]-expected[i][j])<D('1e-70')
        with pytest.raises(ValueError):
            ipf([[1]],[[D(0)]])


def test_constant():
    p = panel()
    p[FORECASTS+['rv']] = 1.
    b,cells,info = evaluate(p,ROSTER)
    assert b[NAMES+RAW].eq(1).all(axis=None)
    assert not b.rectangle.any() and b.s.eq(0).all()
    assert len(cells)==153 and info.cycles.eq(1).all()
    s = summarize(b)
    assert len(s['registry'])==16 and len(s['tests'])==9
    assert len(s['names'])==68 and not s['hypotheses'].passed.any()


def test_cold():
    t,q = inputs()
    b,cells,_ = predict(t.iloc[:0],q,TAU,ROSTER)
    assert b.a.eq(0).all() and len(cells)==51
    assert b[NAMES].eq(1).all(axis=None)
    assert b.n_is.eq(0).all() and not b.rectangle.any()


def test_rectangle():
    t,q = inputs()
    h = t.groupby('ticker').head(2).copy()
    h['G'] = 1.5
    for i in ROSTER[:2]:
        h.loc[h.index[h.ticker==i][0],'G'] = .5
    b,cells,_ = predict(h,q,TAU,ROSTER)
    assert sum(c['rectangle'] for c in cells.values())==4
    assert cells[ROSTER[0],1]['rectangle']
    assert not cells[ROSTER[2],-1]['rectangle']
    assert cells[ROSTER[2],1]['n_is']==0
    assert cells[ROSTER[2],1]['H']==cells[ROSTER[2],1]['S']
    assert b[b.n_is==0].rectangle.eq(False).all()


def test_rare_and_imbalance():
    t,q = inputs()
    h = t[t.ticker==ROSTER[0]]
    r = t[t.ticker==ROSTER[1]].iloc[:1]
    b,cells,_ = predict(pd.concat([h,r]),q,TAU,ROSTER)
    assert cells[ROSTER[2],1]['I']==cells[ROSTER[2],1]['C']
    assert sum(cells[ROSTER[1],s]['n_is'] for s in (-1,0,1))==1
    assert not b.rectangle.any()


def test_scale():
    p = panel()
    a,ca,_ = evaluate(p,ROSTER)
    p[FORECASTS+['rv']] *= 2**15
    b,cb,_ = evaluate(p.sample(frac=1.,random_state=5),ROSTER[::-1])
    pd.testing.assert_frame_equal(ca,cb,check_exact=True)
    for k in ['rv','F','G','lower','upper']+NAMES+RAW:
        x = a.set_index(KEYS).sort_index()[k]
        y = b.set_index(KEYS).sort_index()[k]
        np.testing.assert_allclose(x.astype(float),y.astype(float)/2**15,atol=0.,rtol=1.e-14)
    s = summarize(a)
    assert len(s['support'])==12 and len(s['hypotheses'])==3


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
    a = predict(p,q,TAU,ROSTER)[0]
    p.loc[p.tp>=TAU,['rv']+FORECASTS] = np.nan
    pd.testing.assert_frame_equal(a,predict(p,q,TAU,ROSTER)[0],check_exact=True)
    for day,request in q.groupby('date'):
        b = predict(p[p.tp<TAU],request,TAU,ROSTER)[0]
        pd.testing.assert_frame_equal(b,a[a.date==day].reset_index(drop=True),check_exact=True)


def test_invalid():
    t,q = inputs()
    for v in [np.nan,0.,np.inf]:
        with pytest.raises(ValueError):
            predict(t,q.assign(F=v),TAU,ROSTER)
    with pytest.raises(ValueError):
        predict(t,q.assign(f1=1.),TAU,ROSTER)
    with pytest.raises(ValueError):
        predict(t,pd.concat([q,q]),TAU,ROSTER)
    with pytest.raises(ValueError):
        predict(t,q,TAU,ROSTER[:-1])


def test_sign():
    assert sign(D('1e-55'))==sign(D('-1e-56'))==0
    assert sign(D('-1e-54'))==-1
