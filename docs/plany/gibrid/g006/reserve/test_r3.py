"""Synthetic data only. No historical load."""
import numpy as np
import pandas as pd
import pytest
from cross_r3 import evaluate,predictions,states,join,KEYS,FORECASTS,NEW,FLAGS
from report_r3 import summarize


def sample():
    p = pd.MultiIndex.from_product([range(17),pd.date_range('2018-01-03','2018-11-15',freq='9D')],
                                  names=KEYS).to_frame(index=False)
    t = p.date.dt.day+p.ticker
    return p.assign(tp=p.date+pd.to_timedelta(22+p.ticker%3,unit='D'),F=1.,
                    rv=(t%5+1.)/2,G=np.select([t%3==1,t%3==2],[.5,1.5],default=1.),
                    f1=.3+t%7,f5=.5+t%8,g1=1.,g5=1.)


def test_tiny():
    p = sample().iloc[:3].assign(f1=[1.,1.+2.**-52,1.],g1=[1.,1.-2.**-52,1.],f5=1.,g5=1.)
    assert [a for s,a in states(p)]==[0,-1,0]


def test_constant():
    p = sample()
    p[FORECASTS+['rv']] = 1.
    b = evaluate(p)
    assert not b[FLAGS].any(axis=None)
    summary = summarize(b)
    assert len(summary['registry'])==13
    assert (summary['summary'][NEW]==0).all(axis=None)
    assert not summary['tests'].passed.any()


def test_projection_rounding():
    p = sample()
    t = pd.Timestamp('2018-04-01')
    h = p.iloc[:1].assign(G=1.,rv=np.nextafter(1.,2.),f1=2.,f5=1.)
    q = p[p.date>=t].iloc[:1].assign(G=1.,f1=2.,f5=1.)
    out = predictions(h,q,t)
    assert out.change0.item() and out.change1.item()
    assert out.m0.item()==out.m1.item()==1.


def test_control():
    p = sample()
    t = pd.Timestamp('2018-04-01')
    h = p.iloc[:2].assign(G=.5,rv=[2.,4.],f1=[2.,.5],f5=1.)
    q = p[p.date>=t].iloc[:1].assign(G=.5,f1=2.,f5=1.)
    a = predictions(h,q,t).iloc[0]
    assert (a.N0,a.n0,a.N1,a.n1)==(2,2,1,1)
    assert a.mstar==pytest.approx((3+17*(3+17)/18)/18)
    assert a.m1==pytest.approx((2+17*(2+17)/18)/18)
    b = predictions(h,q.assign(ticker=21),t).iloc[0]
    assert b.mstar==pytest.approx((3+17)/18)
    c = predictions(h.iloc[:0],q,t).iloc[0]
    assert c.mstar==c.m0==c.m1==1. and c.u==0


def test_scale():
    p = sample()
    a = evaluate(p)
    p[FORECASTS+['rv']] *= 2**15
    b = evaluate(p.sample(frac=1.,random_state=5))
    b[FORECASTS+NEW+['rv','D0','mstar']] /= 2**15
    pd.testing.assert_frame_equal(a.set_index(KEYS).sort_index(),b.set_index(KEYS).sort_index(),check_exact=True)


def test_separated_dates():
    p = sample()
    raw = {h:p.assign(tp=p.date+pd.Timedelta(days=h)) for h in (1,5,22)}
    a = join(raw)
    raw[1]['rv'] = 0.
    pd.testing.assert_frame_equal(a,join(raw))
    with pytest.raises(ValueError):
        join({**raw,1:raw[1].iloc[1:]})
    with pytest.raises(ValueError):
        join({**raw,5:raw[1]})
    with pytest.raises(ValueError):
        join({**raw,5:pd.concat([raw[5],raw[5]])})


def test_future():
    p = sample()
    t = pd.Timestamp('2018-04-01')
    p.loc[0,'tp'] = t
    q = p[(p.date>=t)&(p.date.dt.quarter==2)]
    a = predictions(p,q,t)
    p.loc[p.tp>=t,['rv']+FORECASTS] = np.nan
    pd.testing.assert_frame_equal(a,predictions(p,q,t),check_exact=True)
    for day,request in q.groupby('date'):
        b = predictions(p[p.tp<t],request[KEYS+FORECASTS],t)
        pd.testing.assert_frame_equal(b,a[a.date==day].reset_index(drop=True),check_exact=True)


def test_missing():
    p = sample()
    p.loc[0,'f1'] = np.nan
    with pytest.raises(ValueError):
        evaluate(p)
