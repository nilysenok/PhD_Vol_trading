"""Independent conditional QLIKE scales and strict maturity."""
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
from models_v2.gl3v.gibrid.krug38_core import predict
spec=importlib.util.spec_from_file_location('audit38',Path(__file__).parents[2]/'docs/plany/gibrid/proverka/krug38.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def sample():
    rng=np.random.default_rng(42);dates=pd.bdate_range('2015-01-01',periods=290)
    return pd.concat([pd.DataFrame(dict(ticker=str(i),date=dates,tp=dates+pd.Timedelta(days=5),
        rv=rng.lognormal(-8,1,len(dates)),A=rng.lognormal(-8,.8,len(dates)),B=rng.lognormal(-8,.8,len(dates))))
        for i in range(17)],ignore_index=True)


@pytest.mark.parametrize('rule',['SIGN','TAIL','CROSS'])
def test_independent_conditional_windows(rule):
    p=sample()
    for control in (False,True):np.testing.assert_allclose(predict(p,rule,control),audit.prediction(p,rule,control),rtol=1e-12,atol=1e-14)


def test_known_shrinkage_and_control_cold_start():
    p=sample();p['A']=1.;p['B']=1.;p['rv']=2.
    actual=predict(p,'CROSS');control=predict(p,'CROSS',True)
    date=p.date.unique()[50];n=p.tp.lt(date).sum()
    np.testing.assert_allclose(actual[p.date.eq(date)],(2*n+170)/(n+170),atol=1e-14)
    np.testing.assert_array_equal(control[p.groupby('ticker').cumcount().lt(250)],1.)


def test_future_targets_and_component_predictions():
    p=sample();cutoff=p.tp.iloc[150];changed=p.copy()
    changed.loc[changed.tp.ge(cutoff),'rv']*=1000
    changed.loc[changed.date.gt(cutoff),['A','B']]*=7
    for rule in ('SIGN','TAIL','CROSS'):
        for control in (False,True):
            mask=p.date.le(cutoff)
            np.testing.assert_array_equal(predict(p,rule,control)[mask],predict(changed,rule,control)[mask])
