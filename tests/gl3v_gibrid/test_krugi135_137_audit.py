from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
spec=importlib.util.spec_from_file_location('audit135',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi135_137.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_signs_and_clipping():
    K=np.array([1.,1.,1.]);L=np.array([.01,1.,100.])
    np.testing.assert_allclose(a.disagreement(K,L,135),[-np.log(2),0,np.log(2)])
    np.testing.assert_allclose(a.disagreement(K,L,136),[0,0,np.log(2)])
    np.testing.assert_allclose(a.disagreement(K,L,137),[-np.log(2),0,0])
    with pytest.raises(AssertionError):a.disagreement([0.],[1.],135)


def test_step_limits_and_neutral_disagreement():
    for denominator in (8,4,2):
        s=a.disagreement(np.array([1.,1.,1.]),np.array([.01,1.,100.]),135)
        factor=np.exp(s/denominator)
        assert factor.min()>=2**(-1/denominator)
        assert factor.max()<=2**(1/denominator)
        assert factor[1]==1.


def test_full_forecast_preserves_dividend_and_uses_own_horizon(monkeypatch):
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2020-01-02']),
        'tp':pd.to_datetime(['2020-01-03']),'rv':[1.], 'f_harj':[1.], 'B':[2.], 'period_tag':['full']})
    source=rows[['ticker','date','tp','rv']].assign(M=3.,D=7.,K=1.,L=2.)
    calls=[]
    def supplied(period,h):calls.append(h);return source
    monkeypatch.setattr(a,'support',supplied)
    monkeypatch.setattr(a.lead.status,'forecast',lambda *args:pd.DataFrame({'H44_W75':[2.]}))
    actual=a.forecasts(rows,5,135,None,None)['E2']
    assert calls==[5]
    np.testing.assert_allclose(actual.H135_E2,6*np.sqrt(2)+7)
    np.testing.assert_array_equal(actual.D,[7.])
