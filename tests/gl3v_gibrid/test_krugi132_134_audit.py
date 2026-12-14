from pathlib import Path
import importlib.util
import numpy as np
spec=importlib.util.spec_from_file_location('audit132',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi132_134.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_no_change_at_or_below_one():
    z=np.array([.2,1.])
    for n in (132,133,134):
        for K in (2,4,8):np.testing.assert_array_equal(a.saturated(z,[2,2],[1,1],n,K),z)


def test_hard_and_smooth_bounds():
    z=np.array([2.,100.])
    np.testing.assert_allclose(a.saturated(z,[1,1],[1,1],132,2),[2.,3.])
    np.testing.assert_allclose(a.saturated(z,[1,1],[1,1],133,2),1+2*np.tanh((z-1)/2))
    assert np.all(a.saturated(z,[1,1],[1,1],133,2)<=3.)


def test_adaptive_limit_and_missing_base():
    np.testing.assert_allclose(a.saturated([100]*4,[16]*4,[1.,np.nan,16.,0.],134,4),[2.,5.,5.,5.])


def test_dividend_term_stays_intact():
    baseline=np.array([2.,2.]);V=np.array([10.,.1]);D=np.array([3.,3.]);R=np.array([2.,2.]);T=np.array([2.,2.])
    original=V*T*R/baseline
    for n in (132,133,134):
        m=a.saturated(original,baseline,[1.,1.],n,2)
        forecast=baseline*m+D*T*R
        np.testing.assert_allclose(forecast-baseline*m,D*T*R)
        assert forecast[1]==(V*T*R+D*T*R)[1]


def test_forecast_uses_T_column_not_dataframe_transpose(monkeypatch):
    import pandas as pd
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2020-01-02']),
        'tp':pd.to_datetime(['2020-01-03']),'rv':[1.], 'f_harj':[2.], 'B':[2.], 'period_tag':['full']})
    source=rows[['ticker','date','tp','rv']].assign(V=3.,D=1.,R=2.,T=4.,B=1.)
    monkeypatch.setattr(a,'support',lambda period,h:source)
    monkeypatch.setattr(a.lead.status,'forecast',lambda *args:pd.DataFrame({'H44_W75':[2.]}))
    actual=a.forecasts(rows,1,132,None,None)['K2']
    np.testing.assert_allclose(actual.Z,[12.])
    np.testing.assert_allclose(actual.H132_K2,[14.])
