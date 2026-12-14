import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit102',Path('docs/plany/gibrid/proverka/krugi102_104.py'))
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def test_geometric_premium_excludes_own_price_from_medians():
    index=pd.Series([10.]*252+[20.],index=pd.date_range('2019-01-01',periods=253))
    values=a.geometric_premium(index)
    assert values.iloc[:252].isna().all();np.testing.assert_allclose(values.iloc[-1],2.)


def test_window_statistics_and_three_formulas():
    series=pd.Series([.5,2.,1.5,1.,1.2],index=pd.date_range('2019-01-01',periods=5))
    stats=a.measures(pd.Series(pd.to_datetime(['2019-01-06'])),series,5)
    np.testing.assert_allclose(stats[['a','f','b','c']],[ [1.2,.6,2.,.938] ])
    for n,value in [(102,1.2**3.2),(103,1.2**2*4),(104,1.2**2*1.938)]:np.testing.assert_allclose(a.multiplier(stats,n,[True]),value)


def test_past_peak_persists_after_latest_decline():
    series=pd.Series([2.,.9],index=pd.date_range('2019-01-01',periods=2));stats=a.measures(pd.Series(pd.to_datetime(['2019-01-03'])),series,2)
    np.testing.assert_allclose(a.multiplier(stats,103,[True]),4.)


def test_incomplete_stale_and_regular_day_are_neutral():
    series=pd.Series([2.]*5,index=pd.date_range('2019-01-01',periods=5))
    stats=a.measures(pd.Series(pd.to_datetime(['2019-01-05','2019-01-13'])),series,5)
    for n in (102,103,104):np.testing.assert_array_equal(a.multiplier(stats,n,[True,True]),1.)
    valid=a.measures(pd.Series(pd.to_datetime(['2019-01-06'])),series,5)
    for n in (102,103,104):np.testing.assert_array_equal(a.multiplier(valid,n,[False]),1.)


def test_future_premium_cannot_change_past_windows():
    series=pd.Series(np.arange(1,21)/10,index=pd.date_range('2019-01-01',periods=20));cut=pd.Timestamp('2019-01-15')
    changed=series.where(series.index<cut,99.)
    dates=pd.Series(pd.date_range('2019-01-01',cut))
    for N in (5,22,63):pd.testing.assert_frame_equal(a.measures(dates,series,N),a.measures(dates,changed,N))
