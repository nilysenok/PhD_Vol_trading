"""Independent K34 known answers, coverage, and maturity regression."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug31_core import forecasts,signals,jensen

spec=importlib.util.spec_from_file_location('audit31',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug31.py')
audit=importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


def sample(tickers=17):
    rng=np.random.default_rng(42)
    dates=pd.bdate_range('2015-01-01',periods=290)
    return pd.concat([pd.DataFrame(dict(ticker=str(t),date=dates,tp=dates+pd.Timedelta(days=5),
        rv=rng.lognormal(-8,1,len(dates)),f=rng.lognormal(-8,.8,len(dates))))
        for t in range(tickers)],ignore_index=True)


def test_independent_recursion_and_rolling():
    p=sample()
    actual=forecasts(p); expected=audit.reference(p)
    cols=[c for c in expected if c.startswith(('s_','k_','G31_'))]
    np.testing.assert_allclose(actual[cols],expected[cols],rtol=1e-10,atol=1e-12)


def test_known_common_constant_and_zero_residual():
    p=sample().sort_values(['ticker','date']).reset_index(drop=True)
    p['rv']=p.f*np.exp(.7)
    s=signals(p)
    mature=p.date.gt(p.tp.unique()[22])
    np.testing.assert_allclose(s['ob'][mature],.7,atol=1e-14)
    np.testing.assert_allclose(s['ind'],0,atol=1e-14)


def test_coverage_excludes_under_twelve():
    p=sample(11)
    for value in signals(p).values():
        np.testing.assert_array_equal(value,0)


def test_strict_maturity_mutation():
    p=sample(); cutoff=p.tp.iloc[150]
    altered=p.copy(); altered.loc[altered.tp.ge(cutoff),'rv']*=1000
    before=forecasts(p); after=forecasts(altered)
    mask=before.date.le(cutoff)
    cols=[c for c in before if c.startswith(('s_','k_','G31_'))]
    np.testing.assert_array_equal(before.loc[mask,cols],after.loc[mask,cols])


def test_jensen_known_shrinkage():
    p=sample().sort_values(['ticker','date']).reset_index(drop=True)
    k=jensen(p,p.rv.to_numpy()/2)
    for date in p.date.unique()[::29]:
        n=p.loc[p.tp.lt(date)].groupby('tp').size().iloc[-252:].sum()
        expected=(2*n+170)/(n+170) if n>=170 else 1
        np.testing.assert_allclose(k[p.date.eq(date)],expected,atol=1e-14)
