"""Known answers, independent reference, and future-target mutation."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug30_core import forecasts, mix

spec = importlib.util.spec_from_file_location('audit30',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug30.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def sample():
    rng=np.random.default_rng(42)
    dates=pd.bdate_range('2015-01-01',periods=410)
    return pd.concat([pd.DataFrame(dict(ticker=t,date=dates,tp=dates+pd.Timedelta(days=5),
        rv=rng.lognormal(-8,1,len(dates)),f=rng.lognormal(-8,.8,len(dates))))
        for t in ('A','B','C','D')],ignore_index=True)


def test_exact_tie_chooses_zero():
    p=sample()
    result,alpha=mix(p,p.f.to_numpy())
    np.testing.assert_array_equal(alpha,0)
    np.testing.assert_array_equal(result,p.f)


def test_independent_rolling_reference():
    p=sample()
    actual=forecasts(p)
    expected=audit.reference(p)
    cols=[c for c in expected if c.startswith(('R_','a_','G30_'))]
    np.testing.assert_allclose(actual[cols],expected[cols],rtol=1e-10,atol=1e-12)


def test_strict_target_maturity_and_future_mutation():
    p=sample()
    cutoff=p.date.iloc[200]
    altered=p.copy()
    altered.loc[altered.tp.ge(cutoff),'rv']*=1000
    before=forecasts(p); after=forecasts(altered)
    mask=before.date.le(cutoff)
    cols=[c for c in before if c.startswith(('R_','a_','G30_'))]
    np.testing.assert_array_equal(before.loc[mask,cols],after.loc[mask,cols])


def test_cold_start_ties_real_regression():
    import pytest
    path=Path(__file__).parents[2]/'data/regen/gl3v_gibrid/krug_30/PRED_full_h1.parquet'
    if not path.exists():
        pytest.skip('Local frozen forecasts unavailable')
    p=pd.read_parquet(path)
    p=p.loc[p.date.lt('2017-02-01'),['ticker','date','tp','f','rv']]
    actual=forecasts(p)
    expected=audit.reference(p)
    np.testing.assert_array_equal(actual.a_b22,expected.a_b22)
    np.testing.assert_allclose(actual.G30_b22,expected.G30_b22,rtol=1e-12,atol=1e-14)
