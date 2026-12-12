"""Leading h1 must be mature before long-horizon prediction."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from models_v2.gl3v.gibrid.krug32_core import forecasts,signals

spec=importlib.util.spec_from_file_location('audit32',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug32.py')
audit=importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


def sample():
    rng=np.random.default_rng(42)
    dates=pd.bdate_range('2015-01-01',periods=290)
    return pd.concat([pd.DataFrame(dict(ticker=str(t),date=dates,tp=dates+pd.Timedelta(days=22),
        lead_tp=dates+pd.Timedelta(days=1),lead_u=rng.normal(.1,.8,len(dates)),
        rv=rng.lognormal(-8,1,len(dates)),f=rng.lognormal(-8,.8,len(dates))))
        for t in range(17)],ignore_index=True)


def test_independent_rolling_reference():
    p=sample(); actual=forecasts(p); expected=audit.reference(p)
    cols=[c for c in expected if c.startswith(('s_','k_','G32_'))]
    np.testing.assert_allclose(actual[cols],expected[cols],rtol=1e-10,atol=1e-12)


def test_h1_passes_bitwise():
    p=sample().drop(columns=['lead_tp','lead_u']); result=forecasts(p)
    for layer in ('ob22','ind22','trend'):
        for suffix in ('','_k'):
            np.testing.assert_array_equal(result['G32_'+layer+suffix],result.f)


def test_known_constant_and_shrinkage():
    p=sample().sort_values(['ticker','date']).reset_index(drop=True)
    p['lead_u']=.7
    s=signals(p)
    mature=p.date.gt(p.lead_tp.unique()[25])
    np.testing.assert_allclose(s['ob22'][mature],.7,atol=1e-14)
    np.testing.assert_allclose(s['ind22'][mature],.7*22/(22+170),atol=1e-14)
    np.testing.assert_allclose(s['trend'][mature],0,atol=1e-14)


def test_lead_strict_maturity_mutation():
    p=sample(); cutoff=p.lead_tp.iloc[150]
    changed=p.copy();changed.loc[changed.lead_tp.ge(cutoff),'lead_u']+=10
    before=forecasts(p); after=forecasts(changed)
    cols=[c for c in before if c.startswith(('s_','k_','G32_'))]
    mask=before.date.le(cutoff)
    np.testing.assert_array_equal(before.loc[mask,cols],after.loc[mask,cols])


def test_long_target_strict_maturity_mutation():
    p=sample(); cutoff=p.tp.iloc[150]
    changed=p.copy();changed.loc[changed.tp.ge(cutoff),'rv']*=1000
    before=forecasts(p); after=forecasts(changed)
    cols=[c for c in before if c.startswith(('s_','k_','G32_'))]
    mask=before.date.le(cutoff)
    np.testing.assert_array_equal(before.loc[mask,cols],after.loc[mask,cols])


def test_missing_lead_preserves_long_rows():
    p=sample(); absent=p.index[::37]
    p.loc[absent,'lead_tp']=pd.NaT;p.loc[absent,'lead_u']=np.nan
    actual=forecasts(p); expected=audit.reference(p)
    assert len(actual)==len(p)
    cols=[c for c in expected if c.startswith(('s_','k_','G32_'))]
    np.testing.assert_allclose(actual[cols],expected[cols],rtol=1e-10,atol=1e-12)
    assert np.isfinite(actual[cols]).all().all()
