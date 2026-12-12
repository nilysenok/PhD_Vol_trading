"""Independent rolling regression and fixed-date feature contracts."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug33_35_core import forecasts,regress,features
spec=importlib.util.spec_from_file_location('audit3335',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krugi33_35.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample():
    rng=np.random.default_rng(42);dates=pd.bdate_range('2015-01-01',periods=115)
    return pd.concat([pd.DataFrame(dict(ticker=str(i),date=dates,tp=dates+pd.Timedelta(days=5),
        rv=rng.lognormal(-8,1,len(dates)),f=rng.lognormal(-8,.8,len(dates))))
        for i in range(17)],ignore_index=True)


@pytest.mark.parametrize('n',[33,34,35])
def test_independent_features_and_regression(n):
    p=sample(); actual=forecasts(p,n);expected=audit.reference(p,n)
    cols=[c for c in expected if c.startswith(('x_',f'G{n}_'))]
    np.testing.assert_allclose(actual[cols],expected[cols],rtol=1e-8,atol=1e-12)


@pytest.mark.parametrize('n',[33,34,35])
def test_future_targets_and_forecasts_do_not_change_past(n):
    p=sample();cutoff=p.tp.iloc[60];changed=p.copy()
    changed.loc[changed.tp.ge(cutoff),'rv']*=1000
    changed.loc[changed.date.gt(cutoff),'f']*=7
    a=forecasts(p,n);b=forecasts(changed,n)
    cols=[c for c in a if c.startswith(('x_',f'G{n}_'))];mask=a.date.le(cutoff)
    np.testing.assert_array_equal(a.loc[mask,cols],b.loc[mask,cols])


@pytest.mark.parametrize('n',[33,34,35])
def test_insufficient_cross_section_preserves_forecast(n):
    p=sample().loc[lambda p:p.ticker.isin(['0','1'])].reset_index(drop=True)
    actual=forecasts(p,n)
    for layer in audit.LAYERS[n]:
        assert actual['x_'+layer].isna().all()
        np.testing.assert_array_equal(actual[f'G{n}_{layer}'],actual.f)


def test_known_ols_clipping_intercept_refit_and_warmup():
    p=sample().sort_values(['ticker','date']).reset_index(drop=True)
    x=np.tile(np.linspace(-.5,.5,115),17)
    p['rv']=p.f*np.exp(.2+2*x)
    prediction,signal=regress(p,x)
    expected=audit.fit(p,x)
    np.testing.assert_allclose(prediction,expected,rtol=1e-10,atol=1e-12)
    assert np.abs(signal).max()<=np.log(2)


def test_missing_signals_preserve_rows():
    p=sample();x=np.full(len(p),np.nan)
    prediction,signal=regress(p,x)
    np.testing.assert_array_equal(prediction,p.f)
    np.testing.assert_array_equal(signal,0)
