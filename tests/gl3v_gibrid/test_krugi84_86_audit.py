import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit84',Path('docs/plany/gibrid/proverka/krugi84_86.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_aggregates_order_and_constant():
    z=np.array([[1.,2.,4.],[3.,3.,3.]])
    A=a.aggregate(z,'A');G=a.aggregate(z,'G');R=a.aggregate(z,'R')
    assert G[0]<A[0]<R[0]
    np.testing.assert_allclose([A[1],G[1],R[1]],3.)


def small():
    events,prices=a.inputs();events=events.iloc[:0]
    dates=pd.to_datetime(['2025-03-01','2025-03-03'])
    p=pd.DataFrame({'ticker':'SBER','date':dates,'tp':pd.to_datetime(['2025-03-02','2025-03-04']),'rv':.002,'A':.001,'B':.001,'f_harj':.001,'period_tag':'full'})
    cal=pd.DataFrame({'Q':pd.to_datetime(['2025-03-02','2025-03-04']),'special':True,'first':False})
    med=pd.DataFrame({'d1':[3.,3.],'d5':[1.,1.],'d22':[2.,2.]})
    return p,events,prices,cal,med


def test_public_special_overrides_stress_for_every_form():
    p,events,prices,cal,med=small()
    for n in (84,85,86):
        output=a.forecasts(p,1,n,events,prices,published=cal,levels=med)
        for rule,value in output.items():
            np.testing.assert_array_equal(value.X,0.)
            np.testing.assert_allclose(value[f'H{n}_{rule}'],[.001,.001*19/18])


def test_regular_weekend_origin_zero_correction():
    p,events,prices,cal,med=small();cal['special']=False
    for n in (84,85,86):
        for rule,value in a.forecasts(p,1,n,events,prices,published=cal,levels=med).items():
            assert value.X.iloc[0]==0
            assert value[f'H{n}_{rule}'].iloc[0]==value.baseline_reference.iloc[0]


def test_historical_special_uses_strict_maturity():
    p,events,prices,cal,med=small();p['tp']=pd.to_datetime(['2025-03-03','2025-03-04'])
    for rule,value in a.forecasts(p,1,84,events,prices,published=cal,levels=med).items():
        np.testing.assert_array_equal(value.used,0)
        np.testing.assert_array_equal(value.M,1.)
